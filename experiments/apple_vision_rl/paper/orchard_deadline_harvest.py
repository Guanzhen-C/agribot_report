"""Schedule live landmark acquisition after planning, with a bounded contact horizon."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_canonical_anchor import FRESH_STROKES
from .orchard_native_direction_pair import WRIST_MODE


SCHEMA = "orchard-deadline-landmarks-v1"
MAX_AGE_NS = 10_000_000_000  # Same deadline as the unchanged live stem transport gate.
START_RAD = .003
MOTION_SLACK_S = .40
DISPLACEMENT_S = .90
CAMERA_S = .65
POST_ALIGN_S = 1.08
AFTER_ALIGN_S = .66
TERMINAL_S = 3.55


def contact_budget(stamps, now, remaining_s):
    if len(stamps) not in (1,2) or not 0 < stamps[0] <= stamps[-1] <= now or (
            len(stamps)==2 and stamps[0]==stamps[1]):
        raise ValueError("Require ordered, already acquired wrist timestamps")
    if not math.isfinite(remaining_s) or remaining_s < 0:
        raise ValueError("Invalid contact reservation")
    available = (stamps[0] + MAX_AGE_NS - now) * 1e-9
    return dict(stamps_ns=list(stamps), checked_ns=now, remaining_work_s=remaining_s,
                available_s=available, slack_s=available-remaining_s,
                admitted=now+math.ceil(remaining_s*1e9) <= stamps[0]+MAX_AGE_NS)


def plan_duration(path):
    from agribot_hil_apple.harvest import resample

    return float(resample(path)[2])+MOTION_SLACK_S


def matching_state(expected, measured):
    a, b = (dict(zip(x.joint_state.name,x.joint_state.position,strict=True)) for x in (expected,measured))
    return a.keys()==b.keys() and all(
        abs(a[j]-b[j]) <= (.0004 if "finger" in j else START_RAD) for j in a)


def bridge(base, config):
    from agribot_hil_apple.harvest import pose
    import numpy as np
    from parked_scene import VIEW_DISTANCE
    from scipy.spatial.transform import Rotation
    from task_vla_wire import Action

    from .adaptive_stem_views import MIN_PAIR_M
    from .anchored_reach import transport_angle
    from .chain_oracle import finish_state
    from .contact_protocol import OPEN_M
    from .stem_match_plan import pose_gap
    from .stem_transport_data import FULL_M, progress

    class DeadlineBridge(base):
        def _check_budget(self, phase, remaining_s):
            stamps = [a["stamp"] for a in self.anchors]
            row = contact_budget(stamps,self.arm.get_clock().now().nanoseconds,remaining_s)
            self.arm.event("orchard_contact_budget",phase=phase,**row)
            if not row["admitted"]:
                raise RuntimeError(f"Insufficient lifetime for the remaining checked contact actions ({phase})")

        def _move_checked(self, path, start, target, quat, park):
            arm = self.arm
            checks = self.paper_chain.checks
            measured = arm.state()
            if (not arm.parking_engaged or not matching_state(start,measured) or
                    not checks.valid(measured).valid or
                    np.max(abs(np.asarray(arm.opening())*OPEN_M-OPEN_M))>.0004):
                raise RuntimeError("Measured start does not match the collision-checked trajectory")
            arm.execute(path)
            after = self.current()
            d, q = pose_gap(after,[*target,*quat])
            if (d>.0015 or q>.012 or not arm.parking_engaged or
                    pose_gap(park,arm.wait_observation()["base_in_world"])[0]>.004):
                raise RuntimeError("Prepared motion did not reach its checked parked pose")
            return after, d

        def sniff(self):
            arm = self.arm
            ready = unique(arm.report["events"],"task_policy_step",action="ADVANCE",accepted=True)
            if (not ready or ready["guard_state"]!="pregrasp" or ready["model"]!=self.model or
                    self.phase!="pregrasp" or self.close_stamp is not None or self.recording or
                    not arm.parking_engaged or arm.report.get("held_fruit")):
                raise RuntimeError("Only a locked, open native ADVANCE may schedule these observations")
            first = self.frame(self.approach_frame)
            park = arm.wait_observation()["base_in_world"]
            midpoint = self.target+.026*np.asarray(self.direction)
            if (pose_gap(self.current(),[*midpoint,*self.q])[0]>.0025 or
                    pose_gap(first["base"],park)[0]>.004 or pose_gap(self.current(),first["tcp"])[0]>.001):
                raise RuntimeError("Prepared observations must start at the measured forecasting midpoint")

            # Compute all potentially slow geometry checks before the landmark lifetime starts.
            probes, start = [], arm.state()
            for delta in FRESH_STROKES:
                target = self.target+delta*np.asarray(self.direction)
                path = arm.cartesian(start,pose(target,self.q))
                probes.append((path,start,target,self.q,delta))
                start = finish_state(path,start)
            checks = self.paper_chain.checks
            checks.inspect_start(start)
            direction = config["alternate"]["direction"]
            angle = transport_angle(direction,park,checks.grasp,checks.shoulder,checks.stem)
            proof = checks.check(*angle)
            arm.event("advance_direction_rechecked",model=self.model,angle=angle,direction=direction,proof=proof,
                      prior_frame=first["path"],prior_stamp_ns=first["stamp"],vla_step=ready["step"],
                      timing="before either fresh landmark exposure",start_joints=list(start.joint_state.position))
            if proof["labels"]!=[1]*4 or checks.last_staging is None:
                raise RuntimeError("No complete direction certificate from the prepared second landmark pose")
            switch, pre, axis, quat = checks.last_staging
            at_staging = finish_state(switch,start)
            terminal = pre+VIEW_DISTANCE*axis
            advance = arm.cartesian(at_staging,pose(terminal,quat))
            switch_s, advance_s = map(plan_duration,(switch,advance))
            arm.event("orchard_contact_plan_ready",model=self.model,switch_s=switch_s,advance_s=advance_s,
                      minimum_observation_spacing_m=MIN_PAIR_M)

            anchors = []
            for i,(path,initial,target,orientation,delta) in enumerate(probes):
                if i:
                    row = contact_budget([anchors[0]["stamp"]],
                                         arm.get_clock().now().nanoseconds,
                                         plan_duration(path)+CAMERA_S+switch_s+advance_s+DISPLACEMENT_S+TERMINAL_S)
                    arm.event("orchard_second_view_budget",first_anchor_ns=anchors[0]["stamp"],
                              available_s=row["available_s"],remaining_work_s=row["remaining_work_s"],
                              admitted=row["admitted"])
                    if not row["admitted"]:
                        raise RuntimeError("First observation cannot survive the second view and remaining motion")
                self._move_checked(path,initial,target,orientation,park)
                step,_,wrist,overview = self.approach_frame
                self.observe(step,f"_deadline_canonical_{i}",after=(wrist,overview))
                seen = self.frame(self.approach_frame)
                # The target offset is verified against measured FK before using its stand-off.
                if (pose_gap(seen["tcp"],[*target,*orientation])[0]>.0015 or
                        pose_gap(seen["base"],park)[0]>.004 or abs(progress(first,seen)-(delta-.026))>.0025):
                    raise RuntimeError("The fresh exposure did not belong to its verified camera stroke")
                anchor = self.anchor(seen,FULL_M-delta)
                if anchor is None:
                    raise RuntimeError("Fresh depth did not support an independent canonical stem axis")
                anchors.append(anchor)
            a,b = anchors
            separation = pose_gap(a["tcp"],b["tcp"])[0]
            if separation<MIN_PAIR_M or a["stamp"]>=b["stamp"]:
                raise RuntimeError("The refreshed axes were not independent observations")
            self.anchors = anchors
            arm.event("paper_stem_temporal_anchors",mode=self.stem_mode,advance_m=separation,
                      original_frame=a["path"],middle_frame=b["path"],anchors=anchors,
                      scope="Two real parked canonical exposures; all direction checks preceded acquisition")
            self._check_budget("switch",switch_s+advance_s+DISPLACEMENT_S+TERMINAL_S)
            actual,error = self._move_checked(switch,start,pre,quat,park)
            arm.event("advance_direction_executed",model=self.model,vla_step=ready["step"],
                      from_tcp=b["tcp"],actual_tcp=actual.tolist(),motion_error_m=error,
                      endpoint_source="live settled FK; redundant image omitted")
            self._check_budget("advance",advance_s+DISPLACEMENT_S+TERMINAL_S)
            self._move_checked(advance,at_staging,terminal,quat,park)
            self.target,self.direction,self.q = pre,axis,quat
            self.lateral = Rotation.from_quat(quat).apply([0.,1.,0.])

        def execute(self, action):
            if action==Action.ADVANCE and not self.axis_interference:
                self.sniff()
                self.phase = "at_stem"
                self._check_budget("displacement",DISPLACEMENT_S+TERMINAL_S)
                self.introduce_displacement()  # Keep the original measured +4 mm intervention.
                return False
            return super().execute(action)

        def observe(self, step, suffix="", after=None):
            if self.phase=="at_stem" and self.axis_interference and not self.recording:
                if suffix=="_axis_recheck":
                    self._check_budget("post_correction_view",POST_ALIGN_S+AFTER_ALIGN_S)
                elif suffix=="_after_checked_alignment":
                    self._check_budget("pre_vote_view",AFTER_ALIGN_S)
                elif not suffix and not self.optics_before_vote:
                    self._check_budget("first_terminal_view",TERMINAL_S)
            return super().observe(step,suffix,after)

    return DeadlineBridge


def freeze(previous, root):
    cfg = read(previous/"comparison.json")
    require_hashes(cfg["inputs"])
    row, = [r for r in cfg["rows"] if r["final_status"]=="scheduled"]
    tree = row["tree"]
    home = previous/f"tree_{tree:03d}"/"learned"
    trace = home/"runs"/f"tree_{tree:03d}_{WRIST_MODE}"/"harvest.json"
    old = read(trace)["events"]
    terminal = unique(old,"paper_bilateral_clearance_verified")
    optical_audit = previous/"optical_age_audit.json"
    audit = read(optical_audit)
    require_hashes(audit["inputs"])
    if (not terminal or terminal["passed"] or max(audit["post_ages_s"])<=10. or
            audit["original_after"]["valid"] or not audit["spatial_only_after"]["valid"]):
        raise ValueError("Expect a native age-limited pre-close observation, not a successful run")
    root.mkdir(parents=True,exist_ok=False)
    files = fingerprints([Path(__file__),previous/"comparison.json",home/"trial.json",trace,optical_audit])
    comparison = root/"comparison.json"
    save(comparison,cfg|dict(inputs=cfg["inputs"]|files,deadline_schema=SCHEMA,
         scope="Same fruit and route, post-diagnostic timing treatment only. All wrist input is newly acquired; "
               "the original 10-second, bilateral clearance and frozen VLA gates remain mandatory."))
    here = root/f"tree_{tree:03d}"/"learned"
    here.mkdir(parents=True)
    save(here/"cohort.json",read(home/"cohort.json"))
    tested = read(home/"trial.json")
    save(here/"trial.json",tested|dict(inputs=tested["inputs"]|files|fingerprints([comparison,here/"cohort.json"])))


def run(root, output):
    from . import orchard_native_direction_pair, terminal_view_switch

    spec = read(root/"comparison.json")
    require_hashes(spec["inputs"])
    if spec["deadline_schema"]!=SCHEMA:
        raise ValueError("Missing isolated deadline comparison")
    row, = [r for r in spec["rows"] if r["final_status"]=="scheduled"]
    bridge_before = terminal_view_switch.bridge
    try:
        terminal_view_switch.bridge = bridge
        orchard_native_direction_pair.run(root,row["tree"],"learned",output)
    finally:
        terminal_view_switch.bridge = bridge_before


def batch(root, replay):
    spec = read(root/"comparison.json")
    row, = [r for r in spec["rows"] if r["final_status"]=="scheduled"]
    tree = row["tree"]
    home = root/f"tree_{tree:03d}"/"learned"
    runs = home/"runs"
    runs.mkdir(exist_ok=True)
    if replay:
        runs = root/"repeat"/replay
        runs.mkdir(parents=True)
    output = runs/f"tree_{tree:03d}_{WRIST_MODE}"
    command = [sys.executable,"-m",__spec__.name,"run","--root",str(root),"--output",str(output)]
    with output.with_suffix(".log").open("x",buffering=1) as fp:
        code = subprocess.run(command,stdout=fp,stderr=subprocess.STDOUT,check=False).returncode
    save(output.with_suffix(".exit.json"),dict(argv=command,tree=tree,mode=WRIST_MODE,code=code))
    print(json.dumps(dict(tree=tree,exit=code,output=str(output))),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","batch"))
    p.add_argument("--root",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--previous",type=lambda s:Path(s).resolve())
    p.add_argument("--output",type=lambda s:Path(s).resolve())
    p.add_argument("--repeat")
    a = p.parse_args()
    if a.action=="freeze" and a.previous:
        freeze(a.previous,a.root)
    elif a.action=="run" and a.output:
        run(a.root,a.output)
    elif a.action=="batch":
        batch(a.root,a.repeat)
    else:
        p.error("Supply the recorded timing failure or an isolated output directory")


if __name__=="__main__":
    main()
