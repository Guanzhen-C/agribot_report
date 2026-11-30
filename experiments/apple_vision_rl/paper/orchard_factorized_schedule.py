"""Separate deadline filtering and same-ray continuation under a common planner."""

import argparse
from contextlib import contextmanager
from functools import partial
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from . import orchard_pre_exposure_schedule as sequence
from .approach_capture import fingerprints,require_hashes
from .joint_stations import digest,read,save


SCHEMA="crossed-original-evidence-age-sequence-v1"
FACTORS={
    "switch_top":(False,False),
    "time_only":(True,False),
    "continue_only":(False,True),
    "combined":(True,True),
}
SEED=2026112140
MAX_CLOCK_LAG_NS=50_000_000
MAX_CLOCK_WAIT_NS=220_000_000


def choice(rows,role):
    time_mask,continuation=FACTORS[role]
    allowed=[q for q in rows if q.get("certified") and math.isfinite(q["score"]) and
             math.isfinite(q["remaining_s"]) and q["remaining_s"]>=0 and
             (q["kind"]=="switch" or continuation and q["kind"]=="continue")]
    if time_mask:
        allowed=[q for q in allowed if math.ceil(
            (q["remaining_s"]+sequence.PREVIEW_MARGIN_S)*1e9)<=sequence.MAX_AGE_NS]
    return max(allowed,key=lambda q:(q["score"],-q["index"],-q["remaining_s"],q["kind"]=="continue"),default=None)


def join_clock(stamp,clock,spin,wall_clock=time.monotonic_ns):
    """Wait for real simulator time, never use a camera timestamp as 'now'."""
    begin=wall_clock()
    before=clock()
    latest=before
    reason=None
    if stamp<=0 or before<=0 or stamp-before>MAX_CLOCK_LAG_NS:
        reason="unpaired clock epoch or invalid exposure"
    while latest<stamp and reason is None:
        if wall_clock()-begin>=MAX_CLOCK_WAIT_NS:
            reason="simulator clock did not reach the image"
            break
        spin()
        updated=clock()
        if updated<latest:
            reason="simulator clock reset"
        latest=updated
    return dict(image_ns=stamp,before_ns=before,after_ns=latest,elapsed_wall_ns=wall_clock()-begin,
                accepted=reason is None,reason=reason)


@contextmanager
def installed(role):
    from rclpy import spin_once
    from . import orchard_deadline_harvest

    old_choice,old_plans=sequence.screened_choice,sequence.plans
    old_bridge=orchard_deadline_harvest.bridge

    def counted(owner,*args):
        arm=owner.arm
        start_wall=time.monotonic_ns()
        start_sim=arm.get_clock().now().nanoseconds
        receipts,selected=old_plans(owner,*args)
        end_sim=arm.get_clock().now().nanoseconds
        arm.event("orchard_factorized_planning",factor_role=role,time_mask=FACTORS[role][0],
                  continuation=FACTORS[role][1],elapsed_wall_ns=time.monotonic_ns()-start_wall,
                  start_sim_ns=start_sim,end_sim_ns=end_sim,path_alternatives=len(receipts),
                  counterfactual={name:choice(receipts,name) for name in FACTORS})
        return receipts,selected

    def bridge(base,config):
        class TimeJoined(sequence.bridge_with_preview(old_bridge,base,config)):
            def observe(self,step,suffix="",after=None):
                result=super().observe(step,suffix,after)
                if suffix in ("_deadline_canonical_0","_deadline_canonical_1"):
                    arm=self.arm
                    report=join_clock(result[2],lambda:arm.get_clock().now().nanoseconds,
                                      lambda:spin_once(arm,timeout_sec=.008))
                    arm.event("orchard_exposure_clock_join",step=step,suffix=suffix,**report)
                    if not report["accepted"]:
                        raise RuntimeError("Original exposure could not be joined to the actual simulator clock")
                return result
        return TimeJoined

    sequence.screened_choice=partial(choice,role=role)
    sequence.plans=counted
    orchard_deadline_harvest.bridge=bridge
    try:
        yield
    finally:
        sequence.screened_choice,sequence.plans=old_choice,old_plans
        orchard_deadline_harvest.bridge=old_bridge


def proxy_registry(study,predecessor,prior,root):
    original=study/"heldout_evaluation"
    alias=root/"registry"/"heldout_evaluation"
    seen={r["tree"] for d in prior for r in d["rows"]}
    for family in ("central_leader","open_v"):
        template=original/family/"evaluation"
        measured=predecessor/f"interim_{family}/verified.json"
        pool=read(measured)
        require_hashes(pool["inputs"])
        registered=alias/family/"evaluation"
        (registered/"interim").mkdir(parents=True)
        (registered/"nominations.json").symlink_to(template/"nominations.json")
        save(registered/"interim/verified.json",pool|dict(
            records=[r for r in pool["records"] if r["tree"] not in seen],inputs=pool["inputs"]|fingerprints([measured]),
            scope="First previously undriven, complete, camera-ranked robust park in this locked topology"))
    (alias/"locked_targets.json").symlink_to(original/"locked_targets.json")
    return alias.parent


def freeze(study,previous,center,optics,weights,root):
    from .orchard_schedule_topology_live import materialize

    archives=[previous/"topology_live_native/audited/verified.json",previous/"open_v_alternate/audited/verified.json"]
    earlier=[read(a) for a in archives]
    for a in earlier:
        require_hashes(a["inputs"])
    root.mkdir(exist_ok=False,parents=True)
    view=proxy_registry(study,previous,earlier,root)
    built=root/"unseen_templates"
    materialize(view,center,optics,weights,built)
    sources=[
        (previous/"topology_live_native/central_leader","mechanism_repeat",False),
        (built/"central_leader","central_leader",True),
        (built/"open_v","open_v",True),
    ]
    references=fingerprints([Path(__file__),*archives])
    jobs=[]
    enrollments=[]
    for j,(old,name,independent) in enumerate(sources):
        ph=old/"protocol.json"
        p=read(ph)
        require_hashes(p["inputs"])
        case=next(r for r in p["runs"] if r["role"]=="scheduled")
        require_hashes(case["inputs"])
        home=Path(case["branch"])
        tree=p["tree"]
        signature=Path(f"tree_{tree:03d}")/sequence.METHOD
        docs=(home/"comparison.json",home/signature/"cohort.json",home/signature/"trial.json")
        cfg,co,tr=map(read,docs)
        originals=references|p["inputs"]|cfg["inputs"]|tr["inputs"]|fingerprints([ph,*docs])
        require_hashes(originals)
        enrollments.append(dict(case=name,tree=tree,site=p["site"],park=p["park_id"],independent=independent,source=str(ph)))
        for role in (list(FACTORS)[j:]+list(FACTORS)[:j]):
            dest=root/name/role/"fresh_front"
            trial=dest/signature
            trial.mkdir(parents=True)
            config=dest/"comparison.json"
            scope=("Previously undriven held-out route" if independent else "Same-tree paper mechanism repeat")
            save(config,cfg|dict(inputs=originals,factor_schema=SCHEMA,factor_role=role,
                 factor_flags=list(FACTORS[role]),scope=scope))
            save(trial/"cohort.json",co)
            save(trial/"trial.json",tr|dict(inputs=tr["inputs"]|originals|fingerprints([config,trial/"cohort.json"])))
            jobs.append(dict(case=name,independent=independent,tree=tree,site=p["site"],park=p["park_id"],
                 archive=p["archive"],role=role,branch=str(dest),inputs=fingerprints([config,trial/"trial.json"])))
    save(root/"protocol.json",dict(schema=SCHEMA,seed=SEED,enrollments=enrollments,runs=jobs,
         factors=FACTORS,inputs=references|fingerprints([view/"heldout_evaluation/locked_targets.json"]),
         scope="All four policies evaluate the same kind of candidate bank; geometry, VLA, real 10s and clock join shared."))
    print(json.dumps(enrollments),flush=True)


def run(branch,output):
    from .orchard_wrist_reacquisition import run as experiment

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("Factorial comparison only launches isolated software simulation")
    config=read(branch/"comparison.json")
    require_hashes(config["inputs"])
    role=config["factor_role"]
    if config["factor_schema"]!=SCHEMA or config["factor_flags"]!=list(FACTORS[role]):
        raise ValueError("Unregistered role or model parameters")
    with installed(role):
        experiment(branch,output)


def batch(root,case=None):
    data=read(root/"protocol.json")
    require_hashes(data["inputs"])
    for task in data["runs"]:
        if case is not None and case!=task["case"]:
            continue
        require_hashes(task["inputs"])
        branch=Path(task["branch"])
        tree=task["tree"]
        folder=branch/f"tree_{tree:03d}"/sequence.METHOD/"runs"
        folder.mkdir(exist_ok=True)
        destination=folder/f"tree_{tree:03d}_{sequence.WRIST_MODE}"
        receipt=destination.with_suffix(".exit.json")
        if receipt.is_file():
            continue
        args=[sys.executable,"-m",__spec__.name,"run","--root",str(branch),"--output",str(destination)]
        print(json.dumps(dict(case=task["case"],role=task["role"],stage="start")),flush=True)
        with destination.with_suffix(".log").open("x",buffering=1) as f:
            code=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=False).returncode
        save(receipt,dict(argv=args,tree=tree,mode=sequence.WRIST_MODE,code=code))
        print(json.dumps(dict(case=task["case"],role=task["role"],exit=code)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","run"))
    for k in ("root","study","previous","center","optics","weights","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    p.add_argument("--case",choices=("mechanism_repeat","central_leader","open_v"))
    a=p.parse_args()
    if a.action=="freeze" and all((a.study,a.previous,a.center,a.optics,a.weights)):
        freeze(a.study,a.previous,a.center,a.optics,a.weights,a.root)
    elif a.action=="batch":
        batch(a.root,a.case)
    elif a.action=="run" and a.output:
        run(a.root,a.output)
    else:
        p.error("Supply locked study inputs, cases, or an isolated destination")
