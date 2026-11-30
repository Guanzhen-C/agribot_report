"""Register a new attempt cohort after correcting the between-probe reset."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess

from .approach_capture import FOLDS, fingerprints, require_hashes
from .collect import EXPERIMENT, simulation_slot
from .joint_stations import read, save
from .stem_match_capture import audit
from .stem_match_plan import SCHEMA


ROOT = Path(__file__).resolve().parent
WORKER = ROOT/"run_stem_match_recovery.sh"


def repeat(root, plan, split):
    paths = root/"attempts"
    paths.mkdir(exist_ok=True)
    with simulation_slot():
        for job in plan["jobs"]:
            if split and job["split"] not in split:
                continue
            ident = job["id"]
            path = paths/f"{ident}.json"
            if path.exists():
                continue
            if shutil.disk_usage(root).free < 2*(1<<30):
                raise RuntimeError("Insufficient space for synchronized ROS recordings")
            out = root/ident
            cmd = ["bash",str(WORKER),"--plan",str(root/"protocol.json"),"--job",ident,"--output",str(out)]
            with out.with_suffix(".log").open("x") as stream:
                result = subprocess.run(cmd,cwd=EXPERIMENT.parents[1],stdout=stream,stderr=subprocess.STDOUT,check=False,
                    env=dict(os.environ,OPENBLAS_NUM_THREADS="2",OMP_NUM_THREADS="2",ROS_LOG_DIR=str(root/"ros_logs")))
            events = out/"harvest.json"
            errors = [e["error"] for e in read(events)["events"] if e["event"]=="stem_match_failure"] if events.is_file() else []
            outcomes = sorted(out.glob("probe_*/outcome.json"))
            files = [events,out/"setup.json",out/"probe_summary.json",*outcomes]
            rec = dict(job=job,exit_code=result.returncode,cmd=cmd,sources=fingerprints(p for p in files if p.is_file()),
                       reason=errors[-1] if errors else None,outcomes=list(map(str,outcomes)))
            save(path,rec)
            print(json.dumps(dict(job=ident,split=job["split"],code=rec["exit_code"],reason=rec["reason"],
                                  labels=Counter(read(p)["label"] for p in outcomes))),flush=True)
            if not (out/"scene/rdk/mission.json").is_file():
                raise RuntimeError(f"No ROS scene started; see {out.with_suffix('.log')}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","record","audit"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--previous",type=Path)
    p.add_argument("--split",action="append",choices=FOLDS)
    p.add_argument("--result",type=Path)
    opt = p.parse_args()
    root = opt.output.resolve()
    if opt.command=="freeze":
        old = read(opt.previous)
        if old["schema"]!=SCHEMA:
            raise ValueError("Need the original fixed-TCP cohort")
        require_hashes(old["inputs"])
        require_hashes(read(Path(old["catalogue"]))["fingerprints"])
        root.mkdir(exist_ok=False,parents=True)
        data = old | dict(reset="stow_on_failed_reopen",previous=str(opt.previous.resolve()),
                    inputs=old["inputs"]|fingerprints((opt.previous,WORKER,ROOT/"stem_match_recovery.py",Path(__file__))))
        save(root/"protocol.json",data)
        return
    plan = read(root/"protocol.json")
    if plan["reset"]!="stow_on_failed_reopen":
        raise ValueError("Wrong protocol variant")
    require_hashes(plan["inputs"])
    require_hashes(read(Path(plan["catalogue"]))["fingerprints"])
    if opt.command=="record":
        repeat(root,plan,opt.split)
    else:
        audit(opt,plan)


if __name__=="__main__":
    main()
