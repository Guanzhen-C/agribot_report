"""Controlled mobile VLA ablation of an early, persistent stem estimate."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch

from task_vla_wire import Action
from . import mobile_trial
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .contact_protocol import OPEN_M
from .joint_stations import read, save
from .stem_axis import fit_visible
from .stem_axis_benchmark import load_models, maps
from .stem_axis_mobile import StemRollout
from .stem_transport import persistent
from .stem_transport_capture import MID_M
from .stem_transport_data import FULL_M, input_only, progress, rgbd
from .stem_transport_fit import get_terminal, sensed


HERE = Path(__file__).resolve().parent
SCHEMA = "mobile-early-stem-ablation-v1"
MODES = ("control","terminal","temporal")


def change(values, name, data):
    pos = values.index("--"+name)+1
    values[pos:pos+len(data)] = data


def register(source, analysis, output):
    former,science = read(source),read(analysis)
    require_hashes(former["inputs"]|science["inputs"])
    a = list(former["argv"])
    b = list(a)
    change(b,"site",["background_601"])
    change(b,"context-site",["background_647"])
    change(b,"instruction-side",["right"])
    for name,dx in (("start",.09),("park",.09),("exit",.09)):
        i = b.index("--"+name)+1
        b[i] = str(float(b[i])+dx)
    input_paths = (source,analysis,Path(__file__),HERE/"run_stem_transport_mobile.sh",HERE/"stem_axis_mobile.py",
                  HERE/"mobile_trial.py",HERE/"stem_transport.py",HERE/"stem_transport_fit.py")
    if output.exists():
        raise FileExistsError(output)
    save(output,dict(schema=SCHEMA,analysis=str(analysis),modes=list(MODES),inputs=fingerprints(input_paths),
              routes=dict(left=dict(argv=a,site="background_647",delta_m=.004,tree=216),
                          right=dict(argv=b,site="background_601",delta_m=-.004,tree=201)),
              scope="Private Gazebo. Both routes share a checked midpoint pause, then measured signed wrist offset."))


class TrackedRollout(StemRollout):
    def __init__(self,*args,plan,mode,head):
        super().__init__(*args,plan=plan,mode=mode,head=head)
        self.approach_frame = None
        self.anchors = []

    def observe(self,step,suffix="",after=None):
        ob = super().observe(step,suffix,after)
        if self.phase=="pregrasp":
            self.approach_frame = (step,suffix,ob[2],ob[3])
        return ob

    def frame(self, record):
        step,suffix,wrist,_ = record
        path = self.directory/"raw"/f"step_{step:02d}{suffix}.npz"
        f = rgbd(path)
        if wrist!=f["stamp"] or np.max(np.abs(np.asarray(f["jaws"])-OPEN_M))>.0004:
            raise ValueError("The frame does not match the original open-jaw observation")
        return f

    def anchor(self,data,distance):
        if data is None:
            return None
        config = self.axis_head
        item = input_only(data,distance)
        prob, = maps(config["early"],"depth_mask",[item],"cpu")
        result = sensed(item|dict(prob=prob),config["early_cutoff"])
        if result is not None:
            result["sha256"] = file_hash(Path(result["path"]))
        return result

    def sniff(self):
        if self.approach_frame is None or not self.arm.parking_engaged:
            raise RuntimeError("The declared midpoint observation needs a parked, checked approach")
        record = self.approach_frame
        start = self.current()
        self.move(start[:3]+MID_M*np.asarray(self.direction),start[3:])
        finish = self.current()
        executed = float(np.dot(finish[:3]-start[:3],self.direction))
        if abs(executed-MID_M)>.0015:
            raise RuntimeError("The common pre-close observation move did not finish")
        step,_,wrist,overview = record
        try:
            self.observe(step,"_axis_mid",after=(wrist,overview))
            midpoint = self.approach_frame
            first,mid = self.frame(record),self.frame(midpoint)
            between = progress(first,mid)
        except (ValueError,TimeoutError) as error:
            self.arm.event("paper_stem_temporal_anchors",mode=self.stem_mode,mean_advance_m=executed,
                           anchors=[],reason=str(error))
            return
        if self.stem_mode=="temporal":
            self.anchors = [self.anchor(first,FULL_M),self.anchor(mid,FULL_M-between)]
        self.arm.event("paper_stem_temporal_anchors",mode=self.stem_mode,advance_m=executed,
                       original_frame=first["path"],middle_frame=mid["path"],anchors=self.anchors)

    def evidence(self):
        out = super().evidence()
        if out is not None:
            out["stamp"] = self.axis_frame[2]
        return out

    def infer(self,evidence):
        late,cutoff = self.axis_head["late"]
        prob, = maps(late,"depth_mask",[evidence],"cpu")
        if self.stem_mode=="terminal":
            return fit_visible(prob,evidence["xyz"],evidence["roi"],cutoff)
        return persistent(self.anchors,evidence|dict(prob=prob,cutoff=cutoff))

    def execute(self,action):
        if action==Action.ADVANCE and not self.axis_interference:
            self.sniff()
        return super().execute(action)


def run(plan_path, fit_path, route, mode, output):
    if (os.environ.get("ROS_LOCALHOST_ONLY"),os.environ.get("ROS_DOMAIN_ID"))!=("1","96"):
        raise RuntimeError("Do not use this research perturbation outside private Gazebo")
    plan = read(plan_path)
    require_hashes(plan["inputs"])
    if plan["schema"]!=SCHEMA or mode not in plan["modes"]:
        raise ValueError("Wrong mobile comparison configuration")
    specified = plan["routes"][route]
    config = None
    if mode!="control":
        fit = read(fit_path)
        require_hashes(fit["plan"])
        if plan["analysis"] not in fit["plan"]:
            raise ValueError("The calibrated heads were not registered for this route")
        torch.set_num_threads(2)
        config = dict(late=get_terminal(Path(fit["late"])))
        if mode=="temporal":
            selected = fit["heads"][fit["selected"]]
            config.update(early=load_models(selected,"cpu"),early_cutoff=selected["cutoff"])
    old_pick,old_argv = mobile_trial.MobilePick,sys.argv

    class PlannedPick(old_pick):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.harvester.pick = self.timing_pick
            self.report["stem_alignment_study"] = dict(mode=mode,route=route,plan=str(plan_path),
                         plan_sha256=file_hash(plan_path),fit_sha256=file_hash(fit_path) if config else None)

        def make_pick(self,candidate):
            arm = self.harvester
            return TrackedRollout(arm,candidate,arm.side,self.output/"whole_task",plan=specified,mode=mode,head=config)

    try:
        mobile_trial.MobilePick = PlannedPick
        sys.argv = [old_argv[0],*specified["argv"],"--output",str(output)]
        mobile_trial.main()
    finally:
        mobile_trial.MobilePick,sys.argv = old_pick,old_argv


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","run"))
    for name in ("source","analysis","plan","fit","output"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--route",choices=("left","right"))
    p.add_argument("--mode",choices=MODES)
    a = p.parse_args()
    if a.action=="register" and all((a.source,a.analysis,a.output)):
        register(a.source.resolve(),a.analysis.resolve(),a.output.resolve())
    elif a.action=="run" and all((a.plan,a.route,a.mode,a.output)) and (a.fit or a.mode=="control"):
        run(a.plan.resolve(),a.fit.resolve() if a.fit else None,a.route,a.mode,a.output.resolve())
    else:
        p.error("Incomplete registered trial arguments")


if __name__=="__main__":
    main()
