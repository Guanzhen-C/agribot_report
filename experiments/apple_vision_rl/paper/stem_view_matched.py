"""Matched approach-direction by optical intervention study on the rescued fruit."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from . import stem_view_recovery, wrist_handoff
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .chain_features import bake_observation
from .chain_oracle import pose_parts
from .heldout_results import unique
from .joint_stations import read, save
from .stage_budget import FULL_CHAIN


SCHEMA = "matched-angle-optical-handoff-v1"
PLAN = ("a30_pre","a60_post","a60_pre","a30_post")


def freeze(success, adaptive, previous, root):
    cfg = read(adaptive)
    require_hashes(cfg["inputs"])
    h0,h1 = (read(p/"harvest.json")["events"] for p in (previous,success))
    a,b = ([e["angle"] for e in h if e["event"]=="chain_candidate_verified" and e["labels"]==[1]*4] for h in (h0,h1))
    ids = [unique(h,"paper_visual_target_bound")["site"] for h in (h0,h1)]
    states = [read(p/"mission.json")["status"] for p in (previous,success)]
    if a!=[[-.30,-.20]] or b!=[[-.60,-.20]] or len(set(ids))!=1 or states!=["failed","mobile_cargo_succeeded"]:
        raise ValueError("The documented angle/timing confound did not occur in these trials")
    root.mkdir(parents=True,exist_ok=False)
    cases = [dict(id=name,angle=a[0] if "a30" in name else b[0],mode="pre" if name.endswith("_pre") else "post") for name in PLAN]
    save(root/"protocol.json",dict(schema=SCHEMA,adaptive=str(adaptive),handoff=cfg["handoff"],site=ids[0],cases=cases,
         inputs=fingerprints([adaptive,Path(cfg["handoff"]),Path(__file__),Path(__file__).with_name("run_stem_view_matched.sh"),
                            *(p/f for p in (success,previous) for f in ("harvest.json","mission.json"))]),
         scope="Exploratory matched route/direction and challenge. Pose selection is fixed for this experiment only."))


def experiment(root):
    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    if cfg["schema"]!=SCHEMA or tuple(c["id"] for c in cfg["cases"])!=PLAN:
        raise ValueError("Incorrect experimental design")
    return cfg


def run(root, case_id, output):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("Run only in the private orchard simulation")
    cfg = experiment(root)
    case, = [c for c in cfg["cases"] if c["id"]==case_id]
    old = wrist_handoff.rank_recovered

    def matched(chain, model, raw, selected):
        arm,checks = chain.arm,chain.checks
        arm.environment(arm.wait_observation())
        if arm.task_sites.get(model)!=cfg["site"]:
            raise RuntimeError("The registered optical target changed")
        checks.target,checks.grasp,checks.stem,_ = chain.read_target(model)
        if not checks.has_world_object(model):
            raise RuntimeError("Expected the same admitted object")
        checks.inspect_start(arm.state())
        cam = raw["camera_in_base"]
        center,_,_ = bake_observation(raw["rgb"][::2,::2],raw["depth_m"][::2,::2],selected["uv"],cam,float(raw["fov"]))
        reference,_ = pose_parts(checks.target.primitive_poses[0])
        if math.dist(center,reference)>.065:
            raise RuntimeError("The bound wrist observation does not still agree with the scene")
        result = checks.check(*case["angle"])
        arm.event("chain_candidate_verified",model=model,angle=case["angle"],rank=1,planning_attempt=1,
                  matched_case=case_id,**result)
        if tuple(result["labels"])!=FULL_CHAIN:
            raise RuntimeError("The prescribed pose cannot be executed with the current native scene")
        return checks.last_staging

    try:
        wrist_handoff.rank_recovered = matched
        if case["mode"]=="pre":
            stem_view_recovery.execute(Path(cfg["adaptive"]),output)
        else:
            wrist_handoff.execute(Path(cfg["handoff"]),output)
    finally:
        wrist_handoff.rank_recovered = old


def batch(root):
    cfg = experiment(root)
    for case in cfg["cases"]:
        name = case["id"]
        end = root/(name+".json")
        if end.is_file():
            continue
        output = root/name
        if output.exists():
            raise FileExistsError(f"Retain incomplete attempt: {output}")
        argv = [sys.executable,"-m",__spec__.name,"run","--root",str(root),"--case",name,"--output",str(output)]
        print(json.dumps(dict(state="starting",case=case)),flush=True)
        with (root/(name+".log")).open("x",buffering=1) as f:
            p = subprocess.run(argv,stdout=f,stderr=subprocess.STDOUT,check=False)
        save(end,dict(case=case,process_exit=p.returncode,argv=argv,protocol_sha256=file_hash(root/"protocol.json")))
        print(json.dumps(dict(case=case,process_exit=p.returncode)),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","run","batch"))
    for k in ("adaptive","success","previous","root","output"):
        p.add_argument("--"+k,type=lambda x:Path(x).resolve(),required=k=="root")
    p.add_argument("--case",choices=PLAN)
    a = p.parse_args()
    if a.action=="freeze" and a.success and a.adaptive and a.previous:
        freeze(a.success,a.adaptive,a.previous,a.root)
    elif a.action=="run" and a.case and a.output:
        run(a.root,a.case,a.output)
    elif a.action=="batch":
        batch(a.root)
    else:
        p.error("Missing matched intervention inputs")


if __name__=="__main__":
    main()
