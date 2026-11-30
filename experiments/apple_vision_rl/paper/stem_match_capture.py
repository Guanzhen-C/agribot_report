"""Register and audit fixed-robot-pose, pivoted-stem contact pairs."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from .approach_capture import FOLDS, fingerprints, require_hashes
from .collect import EXPERIMENT, simulation_slot
from .contact_protocol import contact_label
from .joint_stations import read, save
from .stem_match_plan import BRANCH_MATCH_M, SCHEMA, branch_point, comparable, pose_gap, schedule


PAPER = Path(__file__).resolve().parent
LAUNCHER = PAPER/"run_stem_match_trial.sh"
OUTCOMES = ("bilateral", "empty", "partial", "other_contact")


def freeze(args):
    catalog = read(args.catalog)
    require_hashes(catalog["fingerprints"])
    source = args.previous.resolve()/"protocol.json"
    audit = args.previous.resolve()/"corpus_audit.json"
    prev, verified = read(source), read(audit)
    require_hashes(verified["inputs"])
    groups = {k:getattr(args,k) for k in FOLDS}
    trees = [t for g in FOLDS for t in groups[g]]
    if len(trees)!=len(set(trees)) or set(groups["test"]) != set(prev["groups"]["test"]):
        raise ValueError("Keep the previously reserved test trees separate from fitting and calibration")
    save_paths = [args.catalog,source,audit,LAUNCHER,Path(__file__),PAPER/"stem_match_plan.py",PAPER/"stem_match_trial.py",
                  PAPER/"contact_trial.py",PAPER/"contact_protocol.py",PAPER/"approach_trial.py",EXPERIMENT/"full_local.py"]
    jobs = []
    for split,ids in groups.items():
        for tree in ids:
            candidates = [j for j in prev["jobs"] if j["tree"]==tree]
            for c in candidates:
                witnesses = [r["trial_record"] for r in verified["rows"] if r["station"]==c["id"] and
                             r["name"] in ("nominal_first","nominal_last") and r["observed_outcome"]=="bilateral"]
                if witnesses:
                    break
            else:
                raise ValueError(f"No prior native neutral-closure witness on tree {tree}")
            save_paths += [Path(p) for p in witnesses]
            jobs.append(dict(id=c["id"],site=c["site"],tree=tree,park=c["park"],split=split,prior_neutral_witnesses=witnesses,
                             probes=schedule(args.seed,tree)))
    root = args.output.resolve()
    root.mkdir(exist_ok=False,parents=True)
    save(root/"protocol.json",dict(schema=SCHEMA,jobs=jobs,groups=groups,catalogue=str(args.catalog.resolve()),chain=prev["chain"],
         inputs=fingerprints(save_paths+[Path(prev["chain"])]),seed=args.seed,
         limitation="New pivot trials on previously qualified parks, not a new-tree mobile trial. Old labels only qualify neutral geometry."))
    print(json.dumps(dict(groups=groups,stations=len(jobs),probes=sum(len(j["probes"]) for j in jobs))),flush=True)


def record(args, plan):
    root = args.output.resolve()
    attempt_dir = root/"attempts"
    attempt_dir.mkdir(exist_ok=True)
    with simulation_slot():
        for job in plan["jobs"]:
            if args.split and job["split"] not in args.split:
                continue
            name = job["id"]
            path = attempt_dir/f"{name}.json"
            if path.exists():
                continue
            if shutil.disk_usage(root).free < 2*(1<<30):
                raise RuntimeError("Insufficient space for the synchronized recordings")
            out = root/name
            cmd = ["bash",str(LAUNCHER),"--plan",str(root/"protocol.json"),"--job",name,"--output",str(out)]
            env = dict(os.environ,OPENBLAS_NUM_THREADS="2",OMP_NUM_THREADS="2",ROS_LOG_DIR=str(root/"ros_logs"))
            with out.with_suffix(".log").open("x") as stream:
                r = subprocess.run(cmd,cwd=EXPERIMENT.parents[1],env=env,stdout=stream,stderr=subprocess.STDOUT,check=False)
            result_paths = sorted(out.glob("probe_*/outcome.json"))
            events = out/"harvest.json"
            errors = [e["error"] for e in read(events)["events"] if e["event"]=="stem_match_failure"] if events.is_file() else []
            artifacts = [out/"setup.json",out/"probe_summary.json",events,*result_paths]
            row = dict(job=job,exit_code=r.returncode,cmd=cmd,reason=errors[-1] if errors else None,
                       sources=fingerprints(p for p in artifacts if p.is_file()),outcomes=list(map(str,result_paths)))
            save(path,row)
            print(json.dumps(dict(job=name,fold=job["split"],exit=r.returncode,reason=row["reason"],
                            labels=dict(Counter(read(p)["label"] for p in result_paths)))),flush=True)
            if not (out/"scene/rdk/mission.json").is_file():
                raise RuntimeError("Research scene did not start; inspect the original wrapper log")


def audit(args, plan):
    root = args.output.resolve()
    sources = fingerprints((root/"protocol.json",))
    result = {k:Counter() for k in FOLDS}
    data = []
    for job in plan["jobs"]:
        visible = root/"attempts"/(job["id"]+".json")
        count = result[job["split"]]
        count["planned"] += len(job["probes"])
        if not visible.is_file():
            count["station_not_run"] += 1
            continue
        attempt = read(visible)
        require_hashes(attempt["sources"])
        if attempt["job"]!=job:
            raise ValueError("Executed station differs from the registered one")
        sources.update(attempt["sources"])
        sources.update(fingerprints((visible,)))
        count["complete_station"] += attempt["exit_code"]==0
        count["unmeasured"] += len(job["probes"])-len(attempt["outcomes"])
        if not attempt["outcomes"]:
            continue
        setup = read(root/job["id"]/"setup.json")
        neutral = None
        anchor = setup["anchor"]
        require_hashes({anchor["path"]:anchor["sha256"]})
        sources[anchor["path"]] = anchor["sha256"]
        for file in map(Path,attempt["outcomes"]):
            trial = read(file)
            spec = job["probes"][trial["index"]]
            if any(trial[k]!=v for k,v in spec.items()) or trial["model"]!=setup["model"]:
                raise ValueError("Unexpected action or fruit in native closure trace")
            label = trial["label"]
            count[label] += 1
            if label not in OUTCOMES:
                continue
            obs = trial["observation"]
            checks = {obs["path"]:obs["sha256"],**trial["source_sha256"]}
            require_hashes(checks)
            sources.update(checks)
            raw = read(Path(trial["sensor_file"]))
            if (raw["model"]!=setup["model"] or raw["command_ns"]<=max(obs["matched_ns"]) or
                    contact_label(raw["contacts"],raw["command_ns"],setup["model"])["label"]!=label):
                raise ValueError("Saved outcome must follow the independent native contact stream")
            with np.load(obs["path"],allow_pickle=False) as frame:
                tcp,base = frame["tcp_in_base"].tolist(),frame["base_in_world"].tolist()
            if tcp!=trial["tcp"] or base!=trial["base"]:
                raise ValueError("Original synchronized pose differed from the claimed observation")
            if neutral is None and trial["angle_deg"]==0:
                neutral = (tcp,base)
            if (neutral is None or not comparable(tcp,base,*neutral) or
                    math.dist(branch_point(trial["fruit_before_close"],setup["stem_m"]),setup["branch_anchor"])>BRANCH_MATCH_M or
                    pose_gap(trial["fruit_before_close"],trial["fruit_after_probe"])[0]>.003):
                count["not_physically_matched"] += 1
                continue
            data.append(dict(id=f"{job['id']}:{trial['index']}",tree=job["tree"],station=job["id"],split=job["split"],
                label=label,preclose=obs["path"],anchor=anchor["path"],trial=str(file),contact=trial["sensor_file"],
                closure_wrist=trial["wrist_file"],tcp_delta_m=math.dist(tcp[:3],neutral[0][:3])))
            count["matched"] += 1
    save(args.result,dict(schema=SCHEMA,counts=result,rows=data,inputs=sources))
    print(json.dumps(result),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command",required=True)
    for name in ("freeze","record","audit"):
        mode = commands.add_parser(name)
        mode.add_argument("--output",type=Path,required=True)
        if name=="freeze":
            for key in ("catalog","previous"):
                mode.add_argument("--"+key,type=Path,required=True)
            for key in FOLDS:
                mode.add_argument("--"+key,type=int,nargs="+",required=True)
            mode.add_argument("--seed",type=int,default=2142)
        if name=="record":
            mode.add_argument("--split",action="append",choices=FOLDS)
        if name=="audit":
            mode.add_argument("--result",type=Path,required=True)
    args = parser.parse_args()
    if args.command=="freeze":
        freeze(args)
    else:
        plan = read(args.output/"protocol.json")
        if plan["schema"]!=SCHEMA:
            raise ValueError("Unexpected stem-match protocol")
        require_hashes(plan["inputs"])
        require_hashes(read(Path(plan["catalogue"]))["fingerprints"])
        (record if args.command=="record" else audit)(args,plan)


if __name__=="__main__":
    main()
