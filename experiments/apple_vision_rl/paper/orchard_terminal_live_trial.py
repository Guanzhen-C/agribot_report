"""Run one isolated native trial with the frozen conditioned terminal mask."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_native_direction_pair import WRIST_MODE
from .orchard_terminal_consensus import inputs, scores, two_axes
from .orchard_terminal_live_replay import ensembles


SCHEMA = "native-conditioned-terminal-mechanism-v1"
HEAD = "two_view_conditioned"


def freeze(root, output):
    model = root/"conditioned_terminal/report.json"
    source = root/"conditioned_terminal/native_frame_replay.json"
    prior = root/"verified_pairs.json"
    spec, match, run = read(model),read(source),read(prior)
    require_hashes(spec["inputs"]|match["inputs"]|run["inputs"])
    old = {r["file"]:r for r in match["rows"]["frozen_unconditioned"]}
    allowed = [r for r in match["rows"][HEAD] if r["cohort"]=="same_tree_repair" and r["stage"]=="before" and
               r["passed"] and r["verified_truth"] and not old[r["file"]]["passed"]]
    if not allowed:
        raise ValueError("The approved head needs a positive native-frame diagnostic before isolating live use")
    case = min(allowed,key=lambda r:(r["tree"],r["method"]))
    tree,method = case["tree"],case["method"]
    doc = read(root/"comparison.json")
    require_hashes(doc["inputs"])
    r, = [v for v in doc["rows"] if v["tree"]==tree and v["final_status"]=="scheduled"]
    old_dir = root/f"tree_{tree:03d}"/method
    prev = read(old_dir/"trial.json")
    require_hashes(prev["inputs"])
    start = output/f"tree_{tree:03d}"/method
    start.mkdir(parents=True)
    data = fingerprints([Path(__file__),root/"comparison.json",model,source,prior,old_dir/"trial.json"])
    config = output/"comparison.json"
    save(config,doc|dict(inputs=doc["inputs"]|data,rows=[r|dict(order=[method])],terminal_head_schema=SCHEMA,
                     conditioned_report=str(model),selected_case=case,
                     scope="One post-diagnostic native mechanism test. Checkpoints, target and route stay fixed; "
                           "only the terminal segmentation head changes. Not a new native generalization sample."))
    stage = start/"cohort.json"
    save(stage,read(old_dir/"cohort.json"))
    save(start/"trial.json",prev|dict(inputs=prev["inputs"]|data|fingerprints([config,stage])))
    print(json.dumps(dict(tree=tree,method=method,head=HEAD)),flush=True)


def conditional_mask(anchors, raw, models):
    geometric = two_axes(anchors,raw,live=True)
    if geometric is None:
        return None
    matrix = inputs(raw,raw["prob"],geometric)
    grid = raw["xyz"]
    eligible = raw["roi"]&(grid[...,0]>=-.026)&(grid[...,0]<=-.008)
    probability = np.zeros_like(raw["prob"])
    if np.any(eligible):
        probability[eligible] = scores(matrix[eligible],models)
    return probability


def trial(root, output):
    from . import orchard_measured_repair,stem_view_recovery
    import torch

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("Conditioned mask trial is limited to local software simulation")
    conf = read(root/"comparison.json")
    require_hashes(conf["inputs"])
    if conf["terminal_head_schema"]!=SCHEMA:
        raise ValueError("Missing the declared one-variable simulation study")
    spec = read(Path(conf["conditioned_report"]))
    require_hashes(spec["inputs"])
    torch.set_num_threads(2)
    fits = ensembles(spec)[HEAD]
    cutoff = spec["cutoffs"][HEAD]
    chosen = conf["selected_case"]
    baseline = stem_view_recovery.choose_pair
    journal = output.with_name(output.name+".terminal_head.jsonl")
    with journal.open("x",buffering=1) as stream:
        def choose(anchors, evidence):
            probability = conditional_mask(anchors,evidence,fits)
            decision = (dict(valid=False,reason="No fresh mutually consistent optical anchors") if probability is None else
                        baseline(anchors,evidence|dict(prob=probability,cutoff=cutoff)))
            stream.write(json.dumps(dict(frame=evidence["frame"],sha256=evidence["sha256"],
                             stamp_ns=evidence["stamp"],decision=decision,cutoff=cutoff))+"\n")
            return decision

        try:
            stem_view_recovery.choose_pair = choose
            orchard_measured_repair.trial(root,chosen["tree"],chosen["method"],output)
        finally:
            stem_view_recovery.choose_pair = baseline


def batch(root):
    manifest = read(root/"comparison.json")
    require_hashes(manifest["inputs"])
    r = manifest["selected_case"]
    tree,method = r["tree"],r["method"]
    tag = f"tree_{tree:03d}"
    folder = root/tag/method/"runs"
    folder.mkdir()
    final = folder/f"{tag}_{WRIST_MODE}"
    cmd = [sys.executable,"-m",__spec__.name,"trial","--root",str(root),"--output",str(final)]
    with final.with_suffix(".log").open("x",buffering=1) as stream:
        code = subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=False).returncode
    save(final.with_suffix(".exit.json"),dict(argv=cmd,tree=tree,mode=WRIST_MODE,code=code))
    print(json.dumps(dict(tree=tree,code=code,output=str(final))),flush=True)


def audit(root, verified, output):
    import torch

    from .adaptive_stem_views import choose_pair
    from .stem_axis_benchmark import maps
    from .stem_transport_data import input_only, rgbd
    from .stem_transport_fit import get_terminal

    conf = read(root/"comparison.json")
    spec_path = Path(conf["conditioned_report"])
    spec = read(spec_path)
    official = read(verified)
    require_hashes(conf["inputs"]|spec["inputs"]|official["inputs"])
    row, = official["runs"]
    if row["status"]!="tested":
        raise ValueError("No executed trajectory to verify")
    path = Path(row["view"]["directory"])
    trace = path/"harvest.json"
    events = read(trace)["events"]
    journal = path.with_name(path.name+".terminal_head.jsonl")
    signatures = fingerprints([Path(__file__),root/"comparison.json",trace,journal,verified,spec_path])
    torch.set_num_threads(2)
    nets = ensembles(spec)[HEAD]
    old_head,old_cutoff = get_terminal(Path(read(Path(spec["stem_fit"]))["late"]))
    pair = unique(events,"paper_stem_temporal_anchors")
    attempts = []
    with journal.open() as fp:
        for line in fp:
            v = json.loads(line)
            source = Path(v["frame"])
            require_hashes({str(source):v["sha256"]})
            signatures[str(source)] = v["sha256"]
            raw = input_only(rgbd(source),None)
            old, = maps(old_head,"depth_mask",[raw],"cpu")
            anchors = pair["anchors"]
            mask = conditional_mask(anchors,raw|dict(prob=old),nets)
            replay = (dict(valid=False,reason="No fresh mutually consistent optical anchors") if mask is None else
                      choose_pair(anchors,raw|dict(prob=mask,cutoff=spec["cutoffs"][HEAD])))
            if replay!=v["decision"] or raw["stamp"]!=v["stamp_ns"] or v["cutoff"]!=spec["cutoffs"][HEAD]:
                raise ValueError("The signed live decision did not reproduce")
            attempts.append(v|dict(frozen_original=choose_pair(anchors,raw|dict(prob=old,cutoff=old_cutoff))))
    if row["mobile"]["full_task"] and not any(r["decision"]["valid"] for r in attempts):
        raise ValueError("A completed native run cannot bypass the conditioned head")
    save(output,dict(inputs=signatures,scope=conf["scope"],attempts=attempts,full_task=row["mobile"]["full_task"],
                     outcome=row["outcome"],error=row["mobile"].get("error")))
    print(json.dumps(dict(attempts=len(attempts),valid=sum(r["decision"]["valid"] for r in attempts),
                         complete=row["mobile"]["full_task"],outcome=row["outcome"])),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","trial","audit"))
    for a in ("root","output","verified"):
        p.add_argument("--"+a,type=lambda s:Path(s).resolve(),required=a=="root")
    v = p.parse_args()
    if v.action=="freeze" and v.output:
        freeze(v.root,v.output)
    elif v.action=="batch":
        batch(v.root)
    elif v.action=="trial" and v.output:
        trial(v.root,v.output)
    elif v.action=="audit" and v.verified and v.output:
        audit(v.root,v.verified,v.output)
    else:
        p.error("Supply the frozen output or executed audit")


if __name__=="__main__":
    main()
