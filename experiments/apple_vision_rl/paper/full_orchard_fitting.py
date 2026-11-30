"""Fit a local SmolVLA action expert using only verified full-route labels and replay."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .full_orchard_dataset import SCHEMA as LEDGER
from .joint_stations import read, save
from .native_orchard_transfer import REPO


SCHEMA = "stock-23-waypoint-whole-task-vla-v1"


def split(rows, exposed, holdout_size=2):
    trees = {row["tree"] for row in rows}
    if len(trees) < 4 or holdout_size < 1:
        raise ValueError("Need completed-route data from at least four trees for train, validation and test")
    untouched = sorted(trees-exposed,key=lambda t:sha256(f"{SCHEMA}:{t}".encode()).digest())
    each = min(holdout_size,(len(trees)-2)//2,len(untouched)//2)
    if not each:
        raise ValueError("Need two different trees untouched by the initial adapter, including its validation")
    validation,test = set(untouched[:each]),set(untouched[each:2*each])
    output = dict(training=[],validation=[],test=[])
    for row in rows:
        group = "validation" if row["tree"] in validation else "test" if row["tree"] in test else "training"
        output[group].append(row)
    return output


def recorded_site(path):
    with np.load(path,allow_pickle=False) as sample:
        key = "selected_site" if "selected_site" in sample.files else "selected"
        return str(sample[key].item())


def freeze(ledger, init, destination, holdout_size=2):
    evidence = read(ledger)
    require_hashes(evidence["inputs"])
    if evidence["schema"] != LEDGER:
        raise ValueError("Start from the audited full-route dataset")
    old_report = init.parent/"adaptation.json"
    profile = read(old_report)
    if not profile["checkpoint_accepted"] or init.name != "lite6_task.safetensors":
        raise ValueError("Use the accepted base task adapter and its training history")
    known = evidence["sites"]

    def read_prior(key):
        rows = []
        for item in profile[key]:
            path = (REPO/item).resolve()
            site = recorded_site(path)
            rows.append(dict(path=str(path),site=site,tree=known[site]["tree"],source="legacy_replay"))
        return rows

    replay, prior_eval = read_prior("train"),read_prior("holdout")
    prior = replay+prior_eval
    data, seen = [], set()
    for site,entry in sorted(known.items()):
        for row in entry["full_route"]:
            path = Path(row["path"]).resolve()
            if row["route_complete"] is not True or row["site"] != site or recorded_site(path) != site:
                raise ValueError("Capture identity or full-route receipt does not match the source")
            if path in seen:
                raise ValueError("Do not count the same recording twice")
            seen.add(path)
            data.append(dict(path=str(path),site=site,tree=entry["tree"],run=row["run"],source="full_route"))
    partition = split(data,{r["tree"] for r in prior},holdout_size)
    partition["training"].extend(replay)
    save(destination,dict(schema=SCHEMA,ledger=str(ledger),init=str(init),view_schema=profile["view_schema"],
         inputs=fingerprints([ledger,init,old_report,Path(__file__),*(Path(r["path"]) for r in data+prior)]),
         groups=partition, scope="Offline skill action imitation only. Old replay teaches the select/align actions "
         "absent from annotated picks. Disjoint new trees are used for validation and a separate test."))
    print(json.dumps({k:dict(samples=len(v),trees=len({r["tree"] for r in v})) for k,v in partition.items()}),
          flush=True)


def fit(protocol, destination, steps):
    from task_vla_wire import RESEARCH_SCHEMA, SCHEMA as BASE_SCHEMA, VISUAL_SCHEMA

    plan = read(protocol)
    require_hashes(plan["inputs"])
    if plan["schema"] != SCHEMA or steps < 100:
        raise ValueError("Use a frozen full-route training split and at least 100 steps")
    groups = plan["groups"]
    trees = [{r["tree"] for r in groups[k]} for k in ("training","validation","test")]
    if (not all(trees) or trees[0]&trees[1] or trees[0]&trees[2] or trees[1]&trees[2]):
        raise ValueError("Keep three nonempty and independently partitioned tree cohorts")
    flag = {BASE_SCHEMA:[],VISUAL_SCHEMA:["--visual-feedback"],RESEARCH_SCHEMA:["--research-feedback"]}[plan["view_schema"]]
    entry = REPO/"experiments/apple_vision_rl/task_vla_policy.py"
    args = [sys.executable,str(entry),"train","--init-task",plan["init"],"--output",str(destination),
            "--require-unseen-fruit","--allow-annotated","--steps",str(steps),"--min-steps","100",*flag]
    for arg,key in (("--train","training"),("--holdout","validation")):
        args += [arg,*(r["path"] for r in groups[key])]
    subprocess.run(args,cwd=REPO,check=True)

    from task_vla_policy import SEED, evaluate, model_for, read_episode, task_adapter_schema
    import torch

    candidate = destination/"lite6_task.safetensors"
    schema = task_adapter_schema(candidate)
    torch.set_num_threads(2)
    model = model_for("cuda",schema)
    observed = [(r["path"],read_episode(Path(r["path"]),schema,True)) for r in groups["test"]]
    initial = Path(plan["init"])
    checks = {}
    for key,path in (("initial",initial),("adapted",candidate)):
        model.restore(path,view_schema=schema)
        torch.manual_seed(SEED)
        results = evaluate(model,observed)
        checks[key] = dict(complete=sum(r["correct"]==r["total"] for r in results),
                           correct_actions=sum(r["correct"] for r in results),
                           total_actions=sum(r["total"] for r in results),results=results)
    save(destination/"independent_tree_test.json",dict(schema=SCHEMA,episodes=len(observed),comparison=checks,
         inputs=fingerprints([protocol,initial,candidate,destination/"adaptation.json",entry]),
         scope="Offline action classification on unused trees; this is not a live harvesting success rate."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode",required=True)
    define = sub.add_parser("freeze")
    run = sub.add_parser("fit")
    path = lambda s:Path(s).resolve()
    for arg in ("ledger","initial-adapter","output"):
        define.add_argument("--"+arg,type=path,required=True)
    define.add_argument("--holdout-size",type=int,default=2)
    run.add_argument("--protocol",type=path,required=True)
    run.add_argument("--output",type=path,required=True)
    run.add_argument("--steps",type=int,default=1200)
    args = parser.parse_args()
    if args.mode=="freeze":
        freeze(args.ledger,args.initial_adapter,args.output,args.holdout_size)
    else:
        fit(args.protocol,args.output,args.steps)
