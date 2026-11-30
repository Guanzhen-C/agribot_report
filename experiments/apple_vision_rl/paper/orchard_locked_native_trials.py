"""Compare fixed policies on the entire remaining native census, with shared execution."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_native_direction_pair import WRIST_MODE


SCHEMA = "locked-census-native-pair-v1"
PAIR_LIMIT = 4


def freeze(root, prompts, center, optics, weights, output):
    from . import orchard_prospective_trials as base
    from .orchard_terminal_live_trial import SCHEMA as TERMINAL

    registration = root/"census.json"
    config = read(registration)
    spec = Path(config["terminal_head"])
    head = read(spec)
    require_hashes(config["inputs"]|head["inputs"])
    past = {x for group in ("fit_trees","threshold_trees","test_trees") for x in head[group]}
    if past&{r["tree"] for r in config["rows"]}:
        raise ValueError("Final stem verifier has an overlap with the fixed new cohort")
    output.mkdir(exist_ok=False)
    compiled = output/"compiled"
    previous = base.PAIR_BUDGET
    try:
        base.PAIR_BUDGET = PAIR_LIMIT
        base.compile(root,prompts,center,optics,weights,compiled)
    finally:
        base.PAIR_BUDGET = previous
    old = read(compiled/"comparison.json")
    inputs = fingerprints([Path(__file__),registration,spec,compiled/"comparison.json"])
    tasks = []
    for row in old["rows"]:
        if row["final_status"]!="scheduled":
            continue
        n = row["tree"]
        slug = f"tree_{n:03d}"
        for method in row["order"]:
            prior = compiled/slug/method
            trial = read(prior/"trial.json")
            require_hashes(trial["inputs"])
            trial_files = inputs|fingerprints([prior/"trial.json",prior/"cohort.json"])
            branch = output/f"{slug}_{method}"
            where = branch/slug/method
            where.mkdir(parents=True)
            info = branch/"comparison.json"
            save(info,old|dict(inputs=old["inputs"]|trial_files,rows=[row|dict(order=[method])],
                 measured_repair="orchard-measured-repair-v1",terminal_head_schema=TERMINAL,
                 locked_schema=SCHEMA,conditioned_report=str(spec),selected_case=dict(tree=n,method=method),
                 scope="Prospective native pair with identical measured endpoint guards and a common frozen terminal head."))
            cohort = where/"cohort.json"
            save(cohort,read(prior/"cohort.json"))
            save(where/"trial.json",trial|dict(inputs=trial["inputs"]|trial_files|fingerprints([cohort,info])))
            tasks.append(dict(tree=n,site=row["site"],method=method,branch=str(branch),inputs=fingerprints([info,where/"trial.json"])))
    ledger = output/"locked.json"
    save(ledger,dict(schema=SCHEMA,inputs=inputs,rows=old["rows"],tasks=tasks,pair_limit=PAIR_LIMIT,
         terminal_head=str(spec),scope="Complete native census denominator preserved. Both policies have the same physical, "
               "VLA, clock and conditional-model settings, no new tree refitting or selective replay."))
    print(json.dumps(dict(registered=len(old["rows"]),pairs=len(tasks)//2,
                          trees=sorted({x["tree"] for x in tasks}))),flush=True)


def trial(root, output):
    from . import orchard_endpoint_repair, orchard_terminal_live_trial

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("Native test is limited to the private software simulator")
    cfg = read(root/"comparison.json")
    require_hashes(cfg["inputs"])
    if cfg.get("locked_schema")!=SCHEMA:
        raise ValueError("The policy and route were not prospectively locked")
    with orchard_endpoint_repair.attach():
        orchard_terminal_live_trial.trial(root,output)


def batch(root):
    ledger = read(root/"locked.json")
    require_hashes(ledger["inputs"])
    for case in ledger["tasks"]:
        require_hashes(case["inputs"])
        c = Path(case["branch"])
        slug = f"tree_{case['tree']:03d}"
        runs = c/slug/case["method"]/"runs"
        runs.mkdir()
        result = runs/f"{slug}_{WRIST_MODE}"
        cmd = [sys.executable,"-m",__spec__.name,"trial","--root",str(c),"--output",str(result)]
        print(json.dumps(dict(tree=case["tree"],method=case["method"],stage="started")),flush=True)
        with result.with_suffix(".log").open("x",buffering=1) as stream:
            code = subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=False).returncode
        save(result.with_suffix(".exit.json"),dict(argv=cmd,tree=case["tree"],mode=WRIST_MODE,code=code))
        print(json.dumps(dict(tree=case["tree"],method=case["method"],exit=code)),flush=True)


def endpoint_evidence(directory, inputs):
    from .orchard_endpoint_repair import FINAL_M, FINAL_RAD, within

    trace = directory/"harvest.json"
    if not trace.is_file():
        return {}
    h = read(trace)["events"]
    inputs |= fingerprints([trace])
    result = unique(h,"orchard_switch_endpoint")
    command = unique(h,"orchard_switch_repair_command")
    budget = unique(h,"orchard_contact_budget",phase="endpoint_repair")
    challenge = unique(h,"orchard_endpoint_backoff_injected")
    if command and (not budget or not budget["admitted"] or budget["sim_time"]>command["sim_time"]):
        raise ValueError("An endpoint repair was commanded without a valid measured reserve")
    if result and result["passed"]:
        name = {"none":"initial_error","settle_only":"settled_error","measured_cartesian":"final_error"}[result["repair"]]
        if not within(result[name],FINAL_M,FINAL_RAD) or (result["repair"]=="measured_cartesian" and not command):
            raise ValueError("A repaired endpoint failed the unchanged station tolerance")
    return dict(endpoint=result,command=command,budget=budget,deliberate_challenge=challenge)


def audit(root, output):
    from . import orchard_prospective_trials, orchard_terminal_live_trial
    from .orchard_measured_evidence import check_repair

    data = read(root/"locked.json")
    require_hashes(data["inputs"])
    evidence = fingerprints([Path(__file__),root/"locked.json"])
    rows = []
    for case in data["tasks"]:
        require_hashes(case["inputs"])
        logs = Path(case["branch"])
        tree,method = case["tree"],case["method"]
        dirname = logs/f"tree_{tree:03d}"/method/"runs"/f"tree_{tree:03d}_{WRIST_MODE}"
        if not dirname.with_suffix(".exit.json").is_file():
            rows.append(dict(tree=tree,method=method,status="not_run"))
            continue
        native, terminal = logs/"verified_pairs.json",logs/"verified_terminal.json"
        if not native.exists():
            orchard_prospective_trials.audit(logs,native)
        original, = read(native)["runs"]
        if not terminal.exists():
            orchard_terminal_live_trial.audit(logs,native,terminal)
        raw = read(terminal)
        require_hashes(read(native)["inputs"]|raw["inputs"])
        evidence |= fingerprints([native,terminal])
        enriched = check_repair(dirname,original,evidence)
        recovered = endpoint_evidence(dirname,evidence)
        rows.append(dict(tree=tree,method=method,status="tested",choice=(original["decision"] or {}).get("choice"),
             verified_head_calls=len(raw["attempts"]),motion_certificate=str(native),**enriched,**recovered))
    count = {}
    for mode in ("learned","projected"):
        a = [r for r in rows if r["method"]==mode and r["status"]=="tested"]
        count[mode] = dict(attempted=len(a),full=sum(r["full_task"] for r in a),choices=sum(
             r["choice"] is not None for r in a),optical_calls=sum(r["verified_head_calls"] for r in a),
             outcomes=dict(Counter(r.get("outcome","startup_or_ingress") for r in a)))
    print(json.dumps(count),flush=True)
    save(output,dict(inputs=evidence,registered=data["rows"],rows=rows,aggregate=count,scope=data["scope"]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","trial","audit"))
    for arg in ("root","output","prompts","center","optics","weights"):
        p.add_argument("--"+arg,type=lambda s:Path(s).resolve(),required=arg=="root")
    a = p.parse_args()
    if a.action=="freeze" and all((a.output,a.prompts,a.center,a.optics,a.weights)):
        freeze(a.root,a.prompts,a.center,a.optics,a.weights,a.output)
    elif a.action=="batch":
        batch(a.root)
    elif a.action=="trial" and a.output:
        trial(a.root,a.output)
    elif a.action=="audit" and a.output:
        audit(a.root,a.output)
    else:
        p.error("Supply signed registration or isolated output")


if __name__=="__main__":
    main()
