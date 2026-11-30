"""Reacquire the canonical view through the joint synchronizer after a bounded correction."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from . import orchard_phase_mobile_challenge as study
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_factorized_schedule import join_clock
from .orchard_native_direction_pair import WRIST_MODE
from .orchard_phase_gate import MAX_SIM_NS, MAX_WALL_NS
from .orchard_phase_mobile_handoff import audit, output_for
from .stem_match_plan import pose_gap


def freeze(source,root):
    origin=source/"protocol.json"
    p=read(origin)
    require_hashes(p["inputs"])
    if not p.get("handoff_fix"):
        raise ValueError("Use the recorded canonical handoff study")
    files=p["inputs"]|fingerprints([origin,Path(__file__)])
    candidates=set()
    for row in p["runs"]:
        src=output_for(Path(row["branch"]),row["tree"])
        h=src/"harvest.json"
        end=src.with_suffix(".exit.json")
        if not h.is_file() or not end.is_file():
            continue
        event=read(h)["events"]
        failed=unique(event,"failed")
        attempted=unique(event,"phase_challenge_position")
        raw=list((src/"whole_task/raw").glob("*_phase_standard_handoff.npz"))
        if (attempted and failed and "canonical staging frame" in failed["error"] and raw and
                not unique(event,"phase_challenge_canonical_handoff")):
            candidates.add(row["tree"])
            files |= fingerprints([h,end,*raw])
    if not candidates:
        raise ValueError("This stationary synchronization diagnostic requires an actual unrecovered handoff")
    scope=("Post-diagnostic reissue only for measured canonical-frame faults. Same actor/target/route/stress, "
           "one checked settling correction and exact optical/actuator timing, no wider thresholds.")
    root.mkdir(exist_ok=False,parents=True)
    rows=[]
    for j in p["runs"]:
        if j["tree"] not in candidates:
            continue
        before=Path(j["branch"])
        require_hashes(j["inputs"])
        old=output_for(before,j["tree"]).parent.parent
        branch=root/f"tree_{j['tree']:05d}"/f"phase_{j['role']}"/"fresh_front"
        folder=output_for(branch,j["tree"]).parent.parent
        folder.mkdir(parents=True)
        c,co,t=branch/"comparison.json",folder/"cohort.json",folder/"trial.json"
        save(c,read(before/"comparison.json")|dict(inputs=files|j["inputs"],recenter=True,scope=scope))
        save(co,read(old/"cohort.json"))
        trial=read(old/"trial.json")
        save(t,trial|dict(inputs=trial["inputs"]|files|fingerprints([c,co])))
        rows.append(j|dict(branch=str(branch),inputs=fingerprints([c,co,t]),independent=False))
    save(root/"protocol.json",p|dict(inputs=files,scope=scope,runs=rows,recenter=True))


@contextmanager
def synchronized_return():
    from agribot_hil_apple.harvest import pose
    from rclpy import spin_once
    from task_vla_wire import Action
    from .orchard_deadline_harvest import plan_duration

    old=study.challenged

    def wrap(base):
        class NativeRecenter(old(base)):
            def execute(self,action):
                if action!=Action.ADVANCE or self.phase!="pregrasp" or not getattr(self,"phase_challenged",False):
                    return super().execute(action)
                arm=self.arm
                journal=arm.report["events"]
                near=unique(journal,"phase_challenge_position")
                vote=unique(journal,"task_policy_step",action="ADVANCE",guard_state="pregrasp",accepted=True)
                if not near or not vote or not arm.parking_engaged or self.close_stamp is not None:
                    raise RuntimeError("Recenter requires the native authorized parked state")
                start_ns=min(e["depth_stamp_ns"] for e in journal if e["event"]=="native_optical_joint_sync" and
                             e["step"]==near["step"] and e["accepted"] and e["depth_stamp_ns"]>near["present_ns"])
                end=start_ns+MAX_SIM_NS
                wall=getattr(self,"retry_wall",time.monotonic_ns())
                nominal=np.r_[self.target,self.q]
                park=arm.wait_observation()["base_in_world"]
                used=[]
                for _ in range(2):
                    current=self.current()
                    if pose_gap(current,nominal)[0]<=.0008:
                        break
                    state=arm.state()
                    route=arm.cartesian(state,pose(nominal[:3],nominal[3:]))
                    duration=plan_duration(route)
                    if arm.get_clock().now().nanoseconds+(duration+.65)*1e9>end:
                        raise RuntimeError("No remaining native time for a checked centering attempt")
                    actual,distance=self._move_checked(route,state,nominal[:3],nominal[3:],park)
                    used.append(duration)
                    arm.event("phase_challenge_center_endpoint",attempt=len(used),position_error_m=distance,
                              xyz=actual[:3].tolist(),desired=nominal.tolist())
                k,_,wr,ov=self.approach_frame
                # Enter at the outermost observer so the paired joint receipt is also produced.
                current=self.observe(k,"_phase_exact_handoff",after=(wr,ov))
                frame=self.frame(self.approach_frame)
                p,r=pose_gap(frame["tcp"],nominal)
                b,br=pose_gap(frame["base"],park)
                c=join_clock(current[2],lambda:arm.get_clock().now().nanoseconds,
                             lambda:spin_once(arm,timeout_sec=.008))
                pair=unique(journal,"native_optical_joint_sync",frame=frame["path"],accepted=True)
                qualifies=(pair is not None and c["accepted"] and c["after_ns"]<=end and
                           time.monotonic_ns()-wall<=MAX_WALL_NS and p<=.001 and r<=.012 and b<=.004 and br<=.015)
                if not qualifies:
                    arm.event("phase_challenge_exact_handoff_rejected",position_error_m=p,angle_rad=r,
                              base_m=b,base_rad=br,synchronized=bool(pair),clock=c,deadline_ns=end)
                    raise RuntimeError("Canonical synchronized handoff exceeded an unchanged verified bound")
                arm.event("phase_challenge_canonical_handoff",step=k,model=self.model,original_observation_ns=start_ns,
                          deadline_ns=end,clock=c,raw=frame["path"],position_error_m=p,actual=frame["tcp"],
                          desired=nominal.tolist(),target_body=park,reference_ns=wr,
                          previous_recovery=bool(unique(journal,"phase_gate_resumed")),planned_return_s=sum(used))
                return super().execute(action)

        return NativeRecenter

    study.challenged=wrap
    try:
        yield
    finally:
        study.challenged=old


def batch(root):
    p=read(root/"protocol.json")
    require_hashes(p["inputs"])
    for j in p["runs"]:
        require_hashes(j["inputs"])
        branch=Path(j["branch"])
        path=output_for(branch,j["tree"])
        end=path.with_suffix(".exit.json")
        if end.exists():
            continue
        path.parent.mkdir(exist_ok=True)
        cli=[sys.executable,"-m",__spec__.name,"run","--root",str(branch),"--output",str(path)]
        print(json.dumps(dict(tree=j["tree"],role=j["role"],stage="corrected_start")),flush=True)
        with path.with_suffix(".log").open("x",buffering=1) as fp:
            rc=subprocess.run(cli,stdout=fp,stderr=subprocess.STDOUT,check=False).returncode
        save(end,dict(argv=cli,tree=j["tree"],mode=WRIST_MODE,code=rc))
        print(json.dumps(dict(tree=j["tree"],role=j["role"],exit=rc)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","run","audit"))
    for k in ("root","source","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    a=p.parse_args()
    if a.action=="freeze" and a.source:
        freeze(a.source,a.root)
    elif a.action=="batch":
        batch(a.root)
    elif a.action=="run" and a.output:
        if not read(a.root/"comparison.json")["recenter"]:
            raise ValueError("The bounded centering correction belongs only to the fixed reissue")
        with synchronized_return():
            study.run(a.root,a.output)
    elif a.action=="audit" and a.output:
        audit(a.root,a.output)
    else:
        p.error("Supply the observed canonical-frame fault or episode output")
