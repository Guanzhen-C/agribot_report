"""Acquire stationary and retracted pregrasp views without authorizing a harvest."""

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_phase_probe import MIN_SPACING_NS, RETRACTION_M, enabled
from .orchard_pre_exposure_schedule import METHOD, WRIST_MODE


SCHEMA="test-only-pregrasp-view-capture-v1"


def freeze(source,root):
    p=source/"protocol.json"
    evidence=source/"audited/verified.json"
    cfg,trial=read(p),read(evidence)
    require_hashes(cfg["inputs"]|trial["inputs"])
    row,=[r for r in cfg["runs"] if r["case"]=="axial"]
    require_hashes(row["inputs"])
    signatures=cfg["inputs"]|trial["inputs"]|row["inputs"]|fingerprints([p,evidence,Path(__file__)])
    tree=row["tree"]
    key=Path(f"tree_{tree:03d}")/METHOD
    here=root/"fresh_front"
    there=Path(row["branch"])
    (here/key).mkdir(parents=True)
    comparison,cohort,mission=(there/f for f in ("comparison.json",key/"cohort.json",key/"trial.json"))
    signed=signatures|read(comparison)["inputs"]|read(mission)["inputs"]
    c,h,t=here/"comparison.json",here/key/"cohort.json",here/key/"trial.json"
    scope="Known held-out fruit used for diagnostic sensing only. No train labels, closure, or loaded result."
    save(c,read(comparison)|dict(inputs=signed,capture_only=SCHEMA,scope=scope))
    save(h,read(cohort))
    save(t,read(mission)|dict(inputs=signed|fingerprints([c,h])))
    job=row|dict(branch=str(here),inputs=fingerprints([c,h,t]))
    save(root/"protocol.json",dict(schema=SCHEMA,job=job,inputs=signed,scope=scope))


def capture(parent):
    from agribot_hil_apple.harvest import pose

    from .chain_oracle import finish_state
    from .orchard_deadline_harvest import plan_duration
    from .stem_match_plan import pose_gap

    class ObserveOnly(parent):
        def observe(self,step,suffix="",after=None):
            base=super(parent,self).observe
            sample=base(step,suffix,after)
            if suffix or self.recording or self.phase!="pregrasp":
                return sample
            arm=self.arm
            _,_,original=self.phase_vote(step,suffix,sample,"original")
            origin=self.current()
            self.phase_body=np.asarray(original["body"],dtype=float)
            self.phase_start_ns=arm.get_clock().now().nanoseconds
            self.phase_wall_ns=time.monotonic_ns()
            if pose_gap(origin,original["tcp"])[0]>.001:
                raise RuntimeError("The parked camera capture needs a measured pregrasp pose")
            self.phase_time()
            target=origin.copy()
            target[:3]-=RETRACTION_M*np.asarray(self.direction)
            start=arm.state()
            out=arm.cartesian(start,pose(target[:3],target[3:]))
            middle=finish_state(out,start)
            back=arm.cartesian(middle,pose(origin[:3],origin[3:]))
            self.phase_time(math.ceil((plan_duration(out)+plan_duration(back)+1.0)*1e9))

            def record(previous,label,tag):
                current=base(step,tag,after=(previous[2]+MIN_SPACING_NS-1,previous[3]+MIN_SPACING_NS-1))
                _,_,row=self.phase_vote(step,tag,current,label,True)
                return current,row

            sample,same=record(sample,"same_pose","_capture_same_pose")
            if pose_gap(origin,same["tcp"])[0]>.0015:
                raise RuntimeError("The stationary control moved")
            self.phase_move(out,start,target,"retreat")
            saved=[]
            for i in range(2):
                sample,shot=record(sample,"probe",f"_capture_retreat_{i}")
                if pose_gap(shot["tcp"],target)[0]>.0015:
                    raise RuntimeError("The actual optical exposure missed the registered retreat")
                saved.append(shot["wrist_ns"])
            self.phase_move(back,middle,origin,"restore_after_capture")
            arm.event("orchard_pregrasp_capture_done", original_ns=original["wrist_ns"],same_pose_ns=same["wrist_ns"],
                      retreated_ns=saved,scope="Observation only. No action permission generated.")
            raise RuntimeError("Registered observation-only capture complete; manipulation intentionally stopped")

    return ObserveOnly


@contextmanager
def capture_only():
    from . import orchard_deadline_harvest

    with enabled("axial"):
        standard=orchard_deadline_harvest.bridge
        orchard_deadline_harvest.bridge=lambda base,cfg:capture(standard(base,cfg))
        try:
            yield
        finally:
            orchard_deadline_harvest.bridge=standard


def run(root):
    from .orchard_wrist_reacquisition import run as native

    p=root/"protocol.json"
    cfg=read(p)
    require_hashes(cfg["inputs"]|cfg["job"]["inputs"])
    if cfg["schema"]!=SCHEMA:
        raise ValueError("No manipulation task can use the observation-only collector")
    job=cfg["job"]
    branch=Path(job["branch"])
    if read(branch/"comparison.json")["capture_only"]!=SCHEMA:
        raise ValueError("Use only the frozen capture branch")
    dest=branch/f"tree_{job['tree']:03d}"/METHOD/"runs"/f"tree_{job['tree']:03d}_{WRIST_MODE}"
    dest.parent.mkdir(exist_ok=False)
    with capture_only():
        try:
            native(branch,dest)
        except RuntimeError:
            if not (dest/"harvest.json").is_file() or not unique(read(dest/"harvest.json")["events"],"orchard_pregrasp_capture_done"):
                raise
    return dest


def audit(root,run_dir):
    from .orchard_phase_probe_evidence import observation_receipts, vote

    lock=root/"protocol.json"
    cfg=read(lock)
    doc=run_dir/"harvest.json"
    h=read(doc)
    stamped=fingerprints([lock,doc,Path(__file__),run_dir/"mission.json",run_dir/"arm_commands.jsonl"])
    require_hashes(cfg["inputs"]|cfg["job"]["inputs"])
    evidence=observation_receipts("axial",h,stamped)
    events=h["events"]
    same,=[e for e in events if e["event"]=="orchard_pregrasp_vote" and e["label"]=="same_pose"]
    vote(same,h["vla"],events,stamped)
    done=unique(events,"orchard_pregrasp_capture_done")
    a,=evidence["original"]
    other=evidence["observations"]
    if (not done or len(other)!=2 or [m["phase"] for m in evidence["motion"]]!=["retreat","restore_after_capture"] or
            math.dist(a["tcp"][:3],same["tcp"][:3])>.0015 or not all(.015<=math.dist(a["tcp"][:3],v["tcp"][:3])<=.021 for v in other) or
            [e["wrist_ns"] for e in other]!=done["retreated_ns"] or any(e["event"]=="task_action_executed" and
            e["action"]!="PREGRASP" for e in events)):
        raise ValueError("The observation capture moved beyond its disclosed physical intervention")
    save(root/"verified.json",dict(inputs=stamped|cfg["inputs"],evidence=evidence,same_pose=same,scope=cfg["scope"]))
    print(json.dumps([dict(stage=q["label"],action=q["action"],margin=q["margin"],
               measured_delta_m=math.dist(q["tcp"][:3],a["tcp"][:3])) for q in (a,same,*other)]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=lambda s:Path(s).resolve())
    p.add_argument("--source",required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    freeze(a.source,a.root)
    audit(a.root,run(a.root))
