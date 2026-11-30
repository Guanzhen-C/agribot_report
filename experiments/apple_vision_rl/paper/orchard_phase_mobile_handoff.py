"""Restore the native staging frame after the controlled mobile view challenge."""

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
from .orchard_phase_mobile_challenge_evidence import audit as original_audit
from .stem_match_plan import pose_gap


def output_for(branch,tree):
    tag = f"tree_{tree:03d}"
    return branch/tag/"learned"/"runs"/f"{tag}_{WRIST_MODE}"


def freeze(original,root):
    first = original/"protocol.json"
    d = read(first)
    require_hashes(d["inputs"])
    if d["study"]!=study.STUDY:
        raise ValueError("Only the original signed geometry mismatch challenge may be repeated")
    observed=[]
    signed=d["inputs"]|fingerprints([first,Path(__file__)])
    for j in d["runs"]:
        branch=Path(j["branch"])
        require_hashes(j["inputs"])
        run=output_for(branch,j["tree"])
        end=run.with_suffix(".exit.json")
        h=run/"harvest.json"
        if end.is_file() and h.is_file():
            events=read(h)["events"]
            challenge=unique(events,"phase_challenge_position")
            error=unique(events,"failed")
            if challenge and error and error["error"]=="The forecast frame must match the actual canonical midpoint":
                signed |= fingerprints([h,end])
                observed.append(str(h))
    if not observed:
        raise ValueError("The repaired handoff needs an actual view-offset failure, not a passing trial")
    scope=d["scope"]+" Diagnostic reissue on the same trees: return and sample the original canonical staging " +        "frame before the move from which the unmodified forecast measures its 26 mm offset."
    root.mkdir(exist_ok=False,parents=True)
    jobs=[]
    for j in d["runs"]:
        old=Path(j["branch"])
        branch=root/f"tree_{j['tree']:05d}"/f"phase_{j['role']}"/"fresh_front"
        work=output_for(branch,j["tree"]).parent.parent
        work.mkdir(parents=True)
        from_dir=output_for(old,j["tree"]).parent.parent
        c,co,t=branch/"comparison.json",work/"cohort.json",work/"trial.json"
        save(c,read(old/"comparison.json")|dict(inputs=signed|j["inputs"],scope=scope,handoff_fix=True))
        save(co,read(from_dir/"cohort.json"))
        base=read(from_dir/"trial.json")
        save(t,base|dict(inputs=signed|j["inputs"]|base["inputs"]|fingerprints([c,co])))
        jobs.append(j|dict(branch=str(branch),inputs=fingerprints([c,co,t]),independent=False))
    save(root/"protocol.json",d|dict(inputs=signed,scope=scope,runs=jobs,handoff_fix=True,source_failures=observed))


@contextmanager
def corrected():
    from agribot_hil_apple.harvest import pose
    from rclpy import spin_once
    from task_vla_wire import Action
    from .orchard_deadline_harvest import plan_duration

    original = study.challenged

    def attach(base):
        class CanonicalHandoff(original(base)):
            def execute(self,action):
                if action!=Action.ADVANCE or self.phase!="pregrasp" or not getattr(self,"phase_challenged",False):
                    return super().execute(action)
                arm=self.arm
                events=arm.report["events"]
                intervention=unique(events,"phase_challenge_position")
                approved=unique(events,"task_policy_step",action="ADVANCE",guard_state="pregrasp",accepted=True)
                accepted=unique(events,"phase_gate_resumed")
                if not approved or not intervention or self.approach_frame is None:
                    raise RuntimeError("The native permitted action must precede its geometrically checked handoff")
                observed=[e["depth_stamp_ns"] for e in events if e["event"]=="native_optical_joint_sync"
                          and e["step"]==intervention["step"] and e["accepted"]]
                first=min(s for s in observed if s>intervention["present_ns"])
                now=arm.get_clock().now().nanoseconds
                deadline=first+MAX_SIM_NS
                start_wall=getattr(self,"retry_wall",time.monotonic_ns())
                if (not now<=deadline or not arm.parking_engaged or self.close_stamp is not None or
                        time.monotonic_ns()-start_wall>MAX_WALL_NS):
                    raise RuntimeError("The original reobservation age cannot cover the canonical handoff")
                park=arm.wait_observation()["base_in_world"]
                before=self.current()
                target=np.r_[self.target,self.q]
                plan_s=0.
                if pose_gap(before,target)[0]>.001:
                    start=arm.state()
                    path=arm.cartesian(start,pose(target[:3],target[3:]))
                    plan_s=plan_duration(path)
                    if arm.get_clock().now().nanoseconds+(plan_s+.65)*1e9>deadline:
                        raise RuntimeError("Checked return plus a new canonical frame exceed the original 8 s budget")
                    self._move_checked(path,start,target[:3],target[3:],park)
                k,_,wa,ov=self.approach_frame
                v=super().observe(k,"_phase_standard_handoff",after=(wa,ov))
                frame=self.frame(self.approach_frame)
                clock=join_clock(v[2],lambda:arm.get_clock().now().nanoseconds,
                                 lambda:spin_once(arm,timeout_sec=.008))
                d,r=pose_gap(frame["tcp"],target)
                body=pose_gap(frame["base"],park)
                if (not clock["accepted"] or clock["after_ns"]>deadline or time.monotonic_ns()-start_wall>MAX_WALL_NS
                        or d>.001 or r>.012 or body[0]>.004 or body[1]>.015):
                    raise RuntimeError("A new measured canonical staging frame did not qualify in time")
                arm.event("phase_challenge_canonical_handoff",step=k,model=self.model,original_observation_ns=first,
                          deadline_ns=deadline,clock=clock,raw=frame["path"],position_error_m=d,
                          actual=frame["tcp"],desired=target.tolist(),target_body=park,reference_ns=wa,
                          previous_recovery=bool(accepted),planned_return_s=plan_s)
                return super().execute(action)

        return CanonicalHandoff

    study.challenged=attach
    try:
        yield
    finally:
        study.challenged=original


def batch(root):
    p=read(root/"protocol.json")
    require_hashes(p["inputs"])
    for j in p["runs"]:
        require_hashes(j["inputs"])
        branch=Path(j["branch"])
        target=output_for(branch,j["tree"])
        receipt=target.with_suffix(".exit.json")
        if receipt.exists():
            continue
        target.parent.mkdir(exist_ok=True)
        call=[sys.executable,"-m",__spec__.name,"run","--root",str(branch),"--output",str(target)]
        print(json.dumps(dict(tree=j["tree"],role=j["role"],stage="reissue_start")),flush=True)
        with target.with_suffix(".log").open("x",buffering=1) as fp:
            code=subprocess.run(call,stdout=fp,stderr=subprocess.STDOUT,check=False).returncode
        save(receipt,dict(argv=call,tree=j["tree"],mode=WRIST_MODE,code=code))
        print(json.dumps(dict(tree=j["tree"],role=j["role"],exit=code)),flush=True)


def audit(root,output):
    original_audit(root,output)
    source=output/"controlled_verified.json"
    d=read(source)
    signed=d["inputs"]|fingerprints([source,Path(__file__)])
    rows=[]
    for r in d["rows"]:
        h=Path(r["run"])/"harvest.json" if r.get("run") else None
        e=read(h)["events"] if h and h.is_file() else []
        endpoint=unique(e,"phase_challenge_canonical_handoff")
        if endpoint:
            f=Path(endpoint["raw"])
            signed |= fingerprints([f])
            optical=unique(e,"native_optical_joint_sync",frame=str(f),accepted=True)
            stamp=endpoint["clock"]["image_ns"]
            with np.load(f,allow_pickle=False) as raw:
                offset=pose_gap(raw["tcp_in_base"],endpoint["desired"])
                b=pose_gap(raw["base_in_world"],endpoint["target_body"])
                if (not optical or optical["sha256"]!=signed[str(f)] or stamp!=int(raw["depth_stamp_ns"]) or
                        offset[0]>.001 or offset[1]>.012 or b[0]>.004 or b[1]>.015):
                    raise ValueError("Valid handoff needs a fresh native measured staging image")
            if not (endpoint["reference_ns"]<stamp<=endpoint["clock"]["after_ns"]<=endpoint["deadline_ns"]==
                    endpoint["original_observation_ns"]+MAX_SIM_NS):
                raise ValueError("The handoff did not preserve the original age budget")
        elif r.get("schedule") or r["stages"].get("full_task"):
            raise ValueError("No downstream scheduler without the verified nominal staging return")
        rows.append(r|dict(handoff=endpoint))
    save(output/"handoff_verified.json",d|dict(inputs=signed,rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","batch","audit"))
    for k in ("root","source","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    a=p.parse_args()
    if a.action=="freeze" and a.source:
        freeze(a.source,a.root)
    elif a.action=="run" and a.output:
        if not read(a.root/"comparison.json").get("handoff_fix"):
            raise ValueError("Missing the signed diagnostic reissue")
        with corrected():
            study.run(a.root,a.output)
    elif a.action=="batch":
        batch(a.root)
    elif a.action=="audit" and a.output:
        audit(a.root,a.output)
    else:
        p.error("Supply the registered comparator, native destination, or audit path")
