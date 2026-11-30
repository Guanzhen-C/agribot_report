"""Reissue only the phase-policy runs that failed before native simulator startup."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_native_direction_pair import WRIST_MODE
from .orchard_phase_gate import enabled
from .orchard_phase_native import SCHEMA, VARIANT


def finish_path(branch, tree):
    tag = f"tree_{tree:03d}"
    return branch/tag/"learned"/"runs"/f"{tag}_{WRIST_MODE}"


def reissue(source, root):
    spec = source/"protocol.json"
    data = read(spec)
    require_hashes(data["inputs"])
    if data["schema"] != SCHEMA:
        raise ValueError("This narrowly scoped reissue requires the frozen phase comparison")
    jobs, signed = [], data["inputs"] | fingerprints([spec, Path(__file__)])
    for j in data["runs"]:
        if j["role"] != "learned":
            continue
        require_hashes(j["inputs"])
        branch = Path(j["branch"])
        run = finish_path(branch, j["tree"])
        result, log = run.with_suffix(".exit.json"), run.with_suffix(".log")
        if run.exists() or read(result)["code"] != 1 or not log.read_text().rstrip().endswith(
                "AttributeError: 'str' object has no attribute 'read_text'"):
            raise ValueError("Do not replace a measured or differently failed attempt")
        signed |= j["inputs"] | fingerprints([result, log])
        jobs.append((j,branch,run,result))
    if not jobs:
        raise ValueError("No pre-start path-type failure was logged")
    root.mkdir(exist_ok=False, parents=True)
    fixed = []
    scope = ("New attempts only after a documented path-type error before Gazebo. "
             "Retain the original exit receipts. Do not count them twice as physical episodes.")
    for j, old, run, original in jobs:
        branch = root/f"tree_{j['tree']:05d}"/"learned"/"fresh_front"
        parent = finish_path(branch,j["tree"]).parent.parent
        parent.mkdir(parents=True)
        c, h, t = branch/"comparison.json", parent/"cohort.json", parent/"trial.json"
        save(c,read(old/"comparison.json") | dict(inputs=signed, bootstrap_corrected=True, scope=scope))
        save(h,read(run.parent.parent/"cohort.json"))
        save(t, read(run.parent.parent/"trial.json") | dict(inputs=signed | fingerprints([c,h])))
        fixed.append(j | dict(branch=str(branch), inputs=fingerprints([c,h,t]), original_exit=str(original)))
    save(root/"protocol.json", data | dict(inputs=signed, runs=fixed, scope=scope))


def run(root, out):
    from .orchard_pregrasp_value import ViewValue
    from .orchard_wrist_reacquisition import run as trial

    d = read(root/"comparison.json")
    require_hashes(d["inputs"])
    if ((os.getenv("ROS_DOMAIN_ID"),os.getenv("ROS_LOCALHOST_ONLY")) != ("96","1") or
            not d.get("bootstrap_corrected") or d["phase_schema"] != SCHEMA or d["phase_role"] != "learned"):
        raise ValueError("The corrected launcher belongs only to the private simulation retry")
    value = ViewValue(Path(d["phase_fit"]), VARIANT)
    with enabled("learned", d["phase_overhead"], value):
        trial(root,out)


def batch(root):
    d = read(root/"protocol.json")
    require_hashes(d["inputs"])
    for job in d["runs"]:
        require_hashes(job["inputs"])
        branch = Path(job["branch"])
        out = finish_path(branch,job["tree"])
        trace = out.with_suffix(".exit.json")
        if trace.exists():
            continue
        out.parent.mkdir(exist_ok=True)
        argv = [sys.executable,"-m",__spec__.name,"run","--root",str(branch),"--output",str(out)]
        print(json.dumps(dict(tree=job["tree"],stage="corrected_start")),flush=True)
        with out.with_suffix(".log").open("x",buffering=1) as stream:
            code = subprocess.run(argv,stdout=stream,stderr=subprocess.STDOUT,check=False).returncode
        save(trace,dict(argv=argv,tree=job["tree"],mode=WRIST_MODE,code=code))
        print(json.dumps(dict(tree=job["tree"],corrected_exit=code)),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("reissue","batch","run"))
    for k in ("root","source","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    a = p.parse_args()
    if a.action == "reissue" and a.source:
        reissue(a.source,a.root)
    elif a.action == "batch":
        batch(a.root)
    elif a.action == "run" and a.output:
        run(a.root,a.output)
    else:
        p.error("Supply the missed startup receipts or the new output directory")
