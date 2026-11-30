"""Dev-only whole VLA trial with a calibrated, camera-based jaw-plane movement."""

import argparse
import math
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from agribot_hil_apple.harvest import pose
from task_vla_rollout import WholePick, quaternion, xyz
from task_vla_wire import Action
from . import mobile_trial
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .contact_protocol import OPEN_M
from .joint_stations import read, save
from .stem_axis import displacement, features, fit_visible
from .stem_axis_benchmark import load_models, maps
from .stem_center_line import MIN_IMPROVEMENT_M
from .stem_match_plan import pose_gap


HERE = Path(__file__).resolve().parent
SCHEMA = "vla-signed-wrist-mobile-comparison-v1"
PRIMARY = "depth_paired"
MODES = ("unadjusted","visual_correction")
OFFSET_M = .004


def register(source, acquisition, analysis, output):
    ledger = read(source)
    require_hashes(ledger["inputs"])
    ar = ledger["argv"][2:]
    i = ar.index("--output")
    del ar[i:i+2]
    for name in ("--site","--context-site"):
        if name not in ar:
            raise ValueError("Reuse the measured paired-identity route")
    registered = read(acquisition)
    if 216 not in registered["groups"]["test"]:
        raise ValueError("The integration route must not be a stem fitting tree")
    inputs = fingerprints((source,acquisition,analysis,Path(__file__),HERE/"mobile_trial.py",
                           HERE/"stem_axis_benchmark.py",HERE/"stem_axis.py",HERE/"run_stem_axis_mobile.sh"))
    if output.exists():
        raise FileExistsError(output)
    save(output,dict(schema=SCHEMA,modes=MODES,axis=PRIMARY,argv=ar,delta_m=OFFSET_M,
                inputs=inputs,analysis=str(analysis),site=ar[ar.index("--site")+1],
                scope="Already operated route, training-disjoint stem tree. Same added checked wrist displacement in both arms."))


class StemRollout(WholePick):
    def __init__(self, *args, plan, mode, head):
        super().__init__(*args)
        self.stem_mode = mode
        self.axis_head = head
        self.axis_plan = plan
        self.axis_frame = None
        self.axis_interference = False
        self.axis_used = False

    def observe(self, step, suffix="", after=None):
        obs = super().observe(step,suffix,after)
        if self.phase=="at_stem":
            self.axis_frame = step,suffix,obs[2],obs[3]
        return obs

    def current(self):
        tcp = self.arm.fk()
        return np.r_[xyz(tcp.position),quaternion(tcp.orientation)]

    def trajectory(self, position, quaternion_):
        return self.arm.cartesian(self.arm.state(),pose(position,quaternion_))

    def move(self, position, quaternion_):
        path = self.trajectory(position,quaternion_)
        if len(path.points)>=2:
            self.arm.execute(path)

    def evidence(self):
        step,suffix,wrist,overview = self.axis_frame
        path = self.directory/"raw"/f"step_{step:02d}{suffix}.npz"
        with np.load(path,allow_pickle=False) as raw:
            if (int(raw["depth_stamp_ns"]),int(raw["overview_stamp_ns"]))!=(wrist,overview):
                raise RuntimeError("The stem policy requires the exact synchronized VLA observation")
            if np.max(np.abs(raw["joint_positions"][-2:]-OPEN_M))>.0004:
                return None
            image,xyz_,roi = features(raw["wrist_rgb"],raw["wrist_depth_m"])
            return dict(frame=str(path),sha256=file_hash(path),xyz=xyz_,roi=roi,x=image,
                        tcp=raw["tcp_in_base"].tolist(),base=raw["base_in_world"].tolist())

    def infer(self, evidence):
        heads,cutoff = self.axis_head
        prob, = maps(heads,PRIMARY,[evidence],"cpu")
        return fit_visible(prob,evidence["xyz"],evidence["roi"],cutoff)

    def introduce_displacement(self):
        arm = self.arm
        if not arm.parking_engaged or self.phase!="at_stem" or self.recording:
            raise RuntimeError("Wrist-pose perturbation needs a locked local VLA grasp")
        start = self.current()
        q = Rotation.from_quat(start[3:])
        requested = self.axis_plan["delta_m"]
        self.move(start[:3]+q.apply([0.,requested,0.]),start[3:])
        end = self.current()
        actual = q.inv().apply(end[:3]-start[:3])
        if abs(actual[1]-requested)>.0006 or np.linalg.norm(actual[[0,2]])>.0008:
            raise RuntimeError("The registered wrist perturbation did not execute")
        self.axis_interference = True
        arm.event("paper_stem_mobile_displacement",mode=self.stem_mode,requested_m=requested,
                  actual_local_m=actual.tolist(),before_tcp=start.tolist(),after_tcp=end.tolist(),
                  scope="Identical checked simulation intervention for both variants")

    def realign(self):
        arm = self.arm
        if self.axis_used or self.axis_frame is None or not self.axis_interference or not arm.parking_engaged:
            raise RuntimeError("Learned motion needs a fresh parked at-stem observation")
        self.axis_used = True
        original = self.evidence()
        if original is None:
            arm.event("paper_stem_mobile_axis",accepted=False,reason="Jaws are not at the measured open position")
            return
        row = dict(frame=original["frame"],frame_sha256=original["sha256"])
        before = self.infer(original)
        shift = displacement(before)
        row.update(proposed_m=shift,before=before)
        start = self.current()
        errors = pose_gap(start,original["tcp"])
        if shift==0. or errors[0]>.0008 or errors[1]>.01:
            arm.event("paper_stem_mobile_axis",accepted=False,reason="No bounded and current sensor proposal",**row)
            return
        q = Rotation.from_quat(start[3:])
        try:
            path = self.trajectory(start[:3]+q.apply([0.,shift,0.]),start[3:])
        except (ValueError,RuntimeError) as error:
            arm.event("paper_stem_mobile_axis",accepted=False,reason=str(error),**row)
            return
        if len(path.points)<2:
            arm.event("paper_stem_mobile_axis",accepted=False,reason="Empty lateral trajectory",**row)
            return
        arm.execute(path)
        step,_,wrist,overview = self.axis_frame
        self.observe(step,"_axis_recheck",after=(wrist,overview))
        current = self.evidence()
        if current is not None:
            after = self.infer(current)
            point = np.asarray(current["tcp"][:3])-start[:3]
            actual = q.inv().apply(point)
            base,angle = pose_gap(original["base"],current["base"])
            accepted = (after["valid"] and abs(before["offset_m"])-abs(after["offset_m"])>=MIN_IMPROVEMENT_M and
                        abs(shift-actual[1])<.0008 and np.linalg.norm(actual[[0,2]])<.0008 and
                        pose_gap(start,current["tcp"])[1]<.01 and base<.004 and angle<.015)
            row.update(after=after,after_frame=current["frame"],after_sha256=current["sha256"],actual_local_m=actual.tolist())
        else:
            accepted = False
        if not accepted:
            self.move(start[:3],start[3:])
            pos,rot = pose_gap(start,self.current())
            if pos>.0008 or rot>.01:
                raise RuntimeError("Rejected wrist adjustment did not return to the checked pose")
            row.update(reverted=True,reason="Fresh RGB-D did not confirm the proposed improvement")
        arm.event("paper_stem_mobile_axis",accepted=bool(accepted),**row)

    def execute(self, action):
        if action==Action.CLOSE and self.axis_head is not None:
            self.realign()
        answer = super().execute(action)
        if action==Action.ADVANCE and not self.axis_interference:
            self.introduce_displacement()
        return answer


def run(plan_path, fit_path, mode, output):
    if (os.environ.get("ROS_LOCALHOST_ONLY"),os.environ.get("ROS_DOMAIN_ID"))!=("1","96"):
        raise RuntimeError("This intervention is only for private loopback Gazebo")
    plan = read(plan_path)
    require_hashes(plan["inputs"])
    if plan["schema"]!=SCHEMA or mode not in plan["modes"] or plan["delta_m"]!=OFFSET_M:
        raise ValueError("Unknown mobile stem comparison")
    head = None
    if mode=="visual_correction":
        fit = read(fit_path)
        require_hashes(fit["plan"])
        if plan["analysis"] not in fit["plan"]:
            raise ValueError("Use the identical, calibration-frozen stem analysis")
        torch.set_num_threads(2)
        config = fit["models"][PRIMARY]
        head = load_models(config,"cpu"),config["cutoff"]
    baseline = mobile_trial.MobilePick

    class StemMobilePick(baseline):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.harvester.pick = self.timing_pick
            self.report["stem_alignment_study"] = dict(mode=mode,plan=str(plan_path),plan_sha256=file_hash(plan_path),
                                                       fit_sha256=None if head is None else file_hash(fit_path))

        def make_pick(self,candidate):
            arm = self.harvester
            return StemRollout(arm,candidate,arm.side,self.output/"whole_task",plan=plan,mode=mode,head=head)

    original = sys.argv
    try:
        # Reuse the existing complete runner's verified navigation and VLA phases in this process only.
        mobile_trial.MobilePick = StemMobilePick
        sys.argv = [original[0],*plan["argv"],"--output",str(output)]
        mobile_trial.main()
    finally:
        mobile_trial.MobilePick = baseline
        sys.argv = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("register","run"))
    for name in ("source","acquisition","analysis","plan","fit","output"):
        parser.add_argument("--"+name,type=Path)
    parser.add_argument("--mode",choices=MODES)
    args = parser.parse_args()
    if args.action=="register" and all((args.source,args.acquisition,args.analysis,args.output)):
        register(args.source.resolve(),args.acquisition.resolve(),args.analysis.resolve(),args.output.resolve())
    elif args.action=="run" and all((args.plan,args.mode,args.output)) and (args.fit or args.mode=="unadjusted"):
        run(args.plan.resolve(),args.fit.resolve() if args.fit else None,args.mode,args.output.resolve())
    else:
        parser.error("Provide the registered plan, model and isolated output")


if __name__=="__main__":
    main()
