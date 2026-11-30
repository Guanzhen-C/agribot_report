"""Isolate one measured submillimetre correction under a simulated under-travel challenge."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_measured_repair import SCHEMA
from .orchard_native_direction_pair import WRIST_MODE


GAIN = .81
CONDITIONS = ("without_refinement","with_refinement")


def freeze(previous, root):
    old = read(previous/"comparison.json")
    prior = previous/"verified_repairs.json"
    evidence = read(prior)
    require_hashes(old["inputs"]|evidence["inputs"])
    picks = sorted({r["tree"] for r in evidence["rows"] if r["full_task"]})
    if old["measured_repair"]!=SCHEMA or not picks:
        raise ValueError("Need a verified route with the unchanged gate before introducing error")
    tree = picks[0]
    row, = [r for r in old["rows"] if r["tree"]==tree and r["final_status"]=="scheduled"]
    original = previous/f"tree_{tree:03d}"/"learned"
    record = read(original/"trial.json")
    require_hashes(record["inputs"])
    signed = fingerprints([Path(__file__),previous/"comparison.json",prior,original/"trial.json"])
    root.mkdir(exist_ok=False,parents=True)
    for c in CONDITIONS:
        span = root/c
        home = span/f"tree_{tree:03d}"/"learned"
        home.mkdir(parents=True)
        p = span/"comparison.json"
        save(p,old|dict(inputs=old["inputs"]|signed,rows=[row|dict(order=["learned"])],injected_gain=GAIN,condition=c,
            scope="Intentional simulation-only first correction under-travel; measure benefit of at most one independent "
                  "optical refinement. Same previously completed tree, not normal or new-tree performance."))
        cohort = home/"cohort.json"
        save(cohort,read(original/"cohort.json"))
        save(home/"trial.json",record|dict(inputs=record["inputs"]|signed|fingerprints([p,cohort])))
    print(json.dumps(dict(tree=tree,conditions=CONDITIONS,gain=GAIN)),flush=True)


def trial(root, output):
    from . import orchard_measured_repair, stem_transport_centered

    manifest = read(root/"comparison.json")
    require_hashes(manifest["inputs"])
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("Challenge is exclusively for private Gazebo")
    if manifest.get("injected_gain")!=GAIN or manifest["condition"] not in CONDITIONS:
        raise ValueError("Missing signed under-travel study")
    row, = manifest["rows"]
    original, refine = stem_transport_centered.centered,orchard_measured_repair.bounded_refinement
    try:
        stem_transport_centered.centered = lambda estimate:GAIN*original(estimate)
        if manifest["condition"]=="without_refinement":
            orchard_measured_repair.bounded_refinement = lambda base:base
        orchard_measured_repair.trial(root,row["tree"],"learned",output)
    finally:
        stem_transport_centered.centered = original
        orchard_measured_repair.bounded_refinement = refine


def batch(root):
    for c in CONDITIONS:
        span = root/c
        row, = read(span/"comparison.json")["rows"]
        tree = row["tree"]
        tag = f"tree_{tree:03d}"
        home = span/tag/"learned/runs"
        home.mkdir()
        run = home/f"{tag}_{WRIST_MODE}"
        cmd = [sys.executable,"-m",__spec__.name,"trial","--root",str(span),"--output",str(run)]
        with run.with_suffix(".log").open("x",buffering=1) as fp:
            ret = subprocess.run(cmd,stdout=fp,stderr=subprocess.STDOUT,check=False).returncode
        save(run.with_suffix(".exit.json"),dict(argv=cmd,tree=tree,mode=WRIST_MODE,code=ret))
        print(json.dumps(dict(condition=c,code=ret,output=str(run))),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","trial"))
    for k in ("root","previous","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    a = p.parse_args()
    if a.action=="freeze" and a.previous:
        freeze(a.previous,a.root)
    elif a.action=="batch":
        batch(a.root)
    elif a.action=="trial" and a.output:
        trial(a.root,a.output)
    else:
        p.error("Supply the prior checked task or an isolated run output")


if __name__=="__main__":
    main()
