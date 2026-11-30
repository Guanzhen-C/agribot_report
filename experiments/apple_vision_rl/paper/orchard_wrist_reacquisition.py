"""Test a prior measured image as a pointing hint, never a contact permission."""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import digest, read, save
from .orchard_cross_stage_assay import common_actions
from .orchard_native_direction_pair import WRIST_MODE


SCHEMA = "native-measured-prior-wrist-reacquisition-v1"
MODES = ("fresh_front","aim_only")
METHOD = "learned"
MAX_STOP_SHIFT = (.10,.25)


def freeze(study,center,optics,weights,root):
    from . import orchard_prospective_trials
    from .orchard_measured_repair import SCHEMA as MEASURED
    from .orchard_native_prospective import SCHEMA as ADMISSION
    from .orchard_terminal_live_trial import SCHEMA as HEAD

    paths=[study/n for n in ("nominations.json","verified.json","body_diagnostic/pair.json")]
    cfg,out,diag=map(read,paths)
    require_hashes(cfg["inputs"]|out["inputs"]|diag["inputs"])
    rows=[]
    for tag,r in out["parks"].items():
        if not r["robust_arm_pair"] or r["first_view"]:
            continue
        old=next((p for p in r["front_frames"] if p["status"]=="captured"),None)
        matched=[v for v in diag["rows"] if v["park"]==tag and v["with_body"]==v["without_body"]]
        if old is not None and len(matched)==len(cfg["residuals"]):
            rows.append((tag,r,old))
    if not rows:
        raise ValueError("Need a robust arm station with a measured but intermittently occluded target")
    tag,passed,prior = min(rows,key=lambda r:r[0])
    tree=passed["tree"]
    origin,=[r for r in cfg["rows"] if r["tree"]==tree]
    station=origin["parks"][tag]
    proof=read(Path(passed["arm_proof"]))
    checked=proof["whole_nominal"]["selected"]["actions"]
    active=proof["common_direction_ids"]
    if not common_actions([proof["nominal_world_directions"][i] for i in active]):
        raise ValueError("Need the same certified world directions across stop conditions")
    actions=[checked[i]|dict(index=j) for j,i in enumerate(active)]
    attrs={k:origin[k] for k in ("tree","site","stratum","previous_wrist_collection","split")}
    conditions=attrs|{k:prior[k] for k in ("base","front_path","front_sha256","pixel","cue")}
    inputs=out["inputs"]|fingerprints([Path(__file__),*paths,Path(prior["front_path"]),Path(passed["arm_proof"])])
    root.mkdir(exist_ok=False)
    stage=root/"input"
    stage.mkdir()
    reg,adm,arms,prompts=[stage/f"{n}.json" for n in ("registration","admission","mechanics","prompts")]
    save(reg,cfg|dict(inputs=inputs,targets=[attrs]))
    save(adm,dict(schema=ADMISSION,outcomes_observed=False,checkpoints=cfg["checkpoints"],inputs=inputs,
         scope="Known-tree same-route intervention. No prospective or policy advantage claim."))
    save(arms,dict(inputs=inputs,records=[attrs|dict(selected=dict(station=station,actions=actions))]))
    save(prompts,dict(inputs=inputs|fingerprints([arms]),rows=[conditions|dict(status="captured")]))
    compile_dir=root/"compiled"
    orchard_prospective_trials.compile(stage,prompts,center,optics,weights,compile_dir)
    branch=f"tree_{tree:03d}"
    original=compile_dir/branch/METHOD
    source=read(original/"trial.json")
    comparison=read(compile_dir/"comparison.json")
    row,=comparison["rows"]
    if row["final_status"]!="scheduled":
        raise ValueError("The physical optical intervention was not correctly registered")
    source_files=fingerprints([original/"trial.json",original/"cohort.json",compile_dir/"comparison.json"])
    for mode in MODES:
        home=root/mode
        here=home/branch/METHOD
        here.mkdir(parents=True)
        comp=home/"comparison.json"
        invoice=here/"cohort.json"
        signed=source_files|comparison["inputs"]|inputs
        save(comp,comparison|dict(inputs=signed,rows=[row|dict(order=[METHOD])],selected_case=dict(tree=tree,method=METHOD),
            reacquisition_schema=SCHEMA,reacquisition_mode=mode,park=tag,observed_aim_profile=prior["profile"],
            terminal_head_schema=HEAD,measured_repair=MEASURED,conditioned_report=cfg["terminal_head"],
            scope="Controlled physical same-tree direct-front versus archived depth aim. Both use the same frozen "
                  "wrist policy, VLA, terminal model, route, exact sensing and contact guards."))
        save(invoice,read(original/"cohort.json"))
        save(here/"trial.json",source|dict(inputs=source["inputs"]|signed|fingerprints([comp,invoice])))
    order=list(MODES)[::(-1 if int(digest(2026112138,tag),16)%2 else 1)]
    save(root/"protocol.json",dict(schema=SCHEMA,tree=tree,site=passed["site"],park=tag,archive=conditions,
         order=order,inputs=inputs|source_files|fingerprints([root/d/"comparison.json" for d in MODES])))
    print(json.dumps(dict(park=tag,tree=tree,older_profile=prior["profile"],order=order)),flush=True)


def may_aim(reference,parked,drift):
    p=np.asarray(reference,dtype=float)
    return p.shape==(3,) and bool(np.isfinite(p).all() and .12<p[0]<.92 and
         abs(p[1])<.67 and .23<p[2]<1.16 and parked and
         0.<=drift[0]<=MAX_STOP_SHIFT[0] and 0.<=drift[1]<=MAX_STOP_SHIFT[1])


@contextmanager
def aim_fallback():
    from . import live_mechanical_wrist as native
    from .stem_match_plan import pose_gap

    initial = native.acquire

    def recover(target,cat,forest,trial,mode,models):
        pose_cue,depth = native.sensor_reprojected_click,native.depth_cue
        expected=trial["archive"]
        require_hashes({expected["front_path"]:expected["front_sha256"]})
        pending={}

        def record(front,base,old):
            uv,prior=pose_cue(front,base,old)
            pending.update(pixel=uv,prior=prior,base=base)
            return uv,prior

        def depth_or_aim(raw,camera,fov,uv):
            if not pending or list(uv)!=pending["pixel"]:
                raise RuntimeError("Only the initial mounted cue can use the previous image")
            prior=pending["prior"]
            failure=None
            try:
                current=depth(raw,camera,fov,uv)
                if math.dist(current,prior)<=.045:
                    return current
                failure="current depth disagrees with the previously measured ray"
            except ValueError as error:
                failure=str(error)
            arm=target.arm
            delta=pose_gap(pending["base"],expected["base"])
            if not may_aim(prior,arm.parking_engaged and not arm.report.get("held_fruit"),delta):
                raise RuntimeError("Previous measured hint is outside the parked search envelope")
            arm.event("orchard_measured_aim_only",prior_frame=expected["front_path"],prior_sha256=expected["front_sha256"],
                      local_point=prior.tolist(),projected_pixel=uv,actual_base=pending["base"],error=delta,
                      why=failure,permission="point the wrist only; both live RGB-D validations remain mandatory")
            return prior

        try:
            native.sensor_reprojected_click,native.depth_cue=record,depth_or_aim
            return initial(target,cat,forest,trial,mode,models)
        finally:
            native.sensor_reprojected_click,native.depth_cue=pose_cue,depth

    native.acquire=recover
    try:
        yield
    finally:
        native.acquire=initial


def run(branch,out):
    from contextlib import nullcontext

    from . import orchard_endpoint_repair,orchard_terminal_live_trial

    cfg=read(branch/"comparison.json")
    local = (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))==("96","1")
    if not (local and cfg["reacquisition_schema"]==SCHEMA and cfg["reacquisition_mode"]==branch.name):
        raise RuntimeError("No hardware or undeclared aim assist may use this experiment")
    require_hashes(cfg["inputs"])
    with orchard_endpoint_repair.attach(), aim_fallback() if branch.name=="aim_only" else nullcontext():
        orchard_terminal_live_trial.trial(branch,out)


def batch(root):
    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    tree=cfg["tree"]
    tag=f"tree_{tree:03d}"
    for mode in cfg["order"]:
        part=root/mode
        parent=part/tag/METHOD/"runs"
        parent.mkdir()
        out=parent/f"{tag}_{WRIST_MODE}"
        args=[sys.executable,"-m",__spec__.name,"run","--root",str(part),"--output",str(out)]
        with out.with_suffix(".log").open("x",buffering=1) as log:
            code=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=False).returncode
        save(out.with_suffix(".exit.json"),dict(argv=args,tree=tree,mode=WRIST_MODE,code=code))
        print(json.dumps(dict(variant=mode,exit=code)),flush=True)


def audit(root):
    from . import orchard_prospective_trials,orchard_terminal_live_trial
    from .stem_match_plan import pose_gap
    from .live_mechanical_wrist import sensor_reprojected_click

    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    signed=fingerprints([Path(__file__),root/"protocol.json"])
    rows=[]
    for mode in MODES:
        where=root/mode
        raw,head=where/"verified_pairs.json",where/"verified_terminal.json"
        if not raw.exists():
            orchard_prospective_trials.audit(where,raw)
        a=read(raw)
        require_hashes(a["inputs"])
        signed |= a["inputs"]|fingerprints([raw])
        r,=a["runs"]
        run=Path(r["view"]["directory"])
        path=run/"harvest.json"
        if path.is_file():
            if not head.exists():
                orchard_terminal_live_trial.audit(where,raw,head)
            b=read(head)
            require_hashes(b["inputs"])
            signed |= b["inputs"]|fingerprints([head])
        events=read(path)["events"] if path.exists() else []
        aim=unique(events,"orchard_measured_aim_only")
        bound=unique(events,"paper_visual_target_bound")
        wrist=unique(events,"native_checked_wrist_identity")
        if aim:
            cue=unique(events,"native_checked_wrist_cue")
            old=cfg["archive"]
            with np.load(run/"whole_task/visual_target_frame.npz",allow_pickle=False) as current:
                uv,prior=sensor_reprojected_click(current["camera_in_base"],aim["actual_base"],old)
                delta=pose_gap(aim["actual_base"],old["base"])
            if (mode!="aim_only" or (aim["prior_frame"],aim["prior_sha256"])!=(old["front_path"],old["front_sha256"]) or
                    not may_aim(prior,True,delta) or aim["projected_pixel"]!=uv or
                    not np.allclose(aim["local_point"],prior,atol=1e-9,rtol=0) or
                    not np.allclose(cue["point"],prior,atol=1e-9,rtol=0) or (bound and not wrist)):
                raise ValueError("The recorded old aim does not match its raw evidence or bypasses confirmation")
        rows.append(dict(variant=mode,aim_used=aim is not None,verified_wrist=wrist is not None,
             parallax_m=wrist["baseline_m"] if wrist else None,full_task=r["mobile"]["full_task"],
             outcome=r["outcome"],error=r["mobile"].get("error"),directory=str(run)))
    save(root/"verified.json",dict(inputs=signed,rows=rows,scope=SCHEMA))
    print(json.dumps(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","batch","run","audit"))
    for k in ("root","study","center","optics","weights","output"):
        p.add_argument("--"+k,type=lambda v:Path(v).resolve(),required=k=="root")
    a=p.parse_args()
    if a.mode=="freeze" and all((a.study,a.center,a.optics,a.weights)):
        freeze(a.study,a.center,a.optics,a.weights,a.root)
    elif a.mode=="batch":
        batch(a.root)
    elif a.mode=="run" and a.output:
        run(a.root,a.output)
    elif a.mode=="audit":
        audit(a.root)
    else:
        p.error("Missing isolated run folder or signed assay source")
