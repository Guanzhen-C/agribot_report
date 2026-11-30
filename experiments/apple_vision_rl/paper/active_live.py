"""Repeat fixed and learned observation policies at frozen physical simulator stops."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess

from .active_views import SCHEMA
from .catalog import file_hash
from .joint_stations import read, save
from .mobile_batch import LAUNCHER, REPO
from .pair_live import analyze


METHODS = ("fixed_reference", "learned")


def freeze(args):
    protocol, fit = read(args.protocol), read(args.fit / "fit.json")
    if protocol["schema"] != SCHEMA or fit["protocol_sha256"] != file_hash(args.protocol):
        raise ValueError("The fitted observation model must belong to this registered dataset")
    source = Path(__file__).parent
    files = [args.protocol, args.fit / "fit.json", args.chain, Path(__file__), LAUNCHER,
             source.parent / "task_vla_rollout.py", *(source / (s+".py") for s in
             ("view_q", "active_views", "mobile_trial", "repark_planning", "chain_oracle", "mobile_batch"))]
    model = fit["variants"]["matched_view_q"]["selected"]
    checkpoint = (args.fit / model["path"]).resolve()
    if checkpoint.parent != args.fit.resolve() or file_hash(checkpoint) != model["sha256"]:
        raise ValueError("Changed deployable observation model")
    inputs = {str(p.resolve()): file_hash(p) for p in [*files, checkpoint]}
    cases = [case for case in protocol["cases"] if case["fold"] == "holdout" and case["stratum"] == "full_stack_unseen"]
    if not cases:
        raise ValueError("No independently registered full-stack tree")
    schedule = []
    for i, case in enumerate(cases):
        side = "right" if i % 2 else "left"
        order = METHODS[::-1] if i % 2 else METHODS
        for method in order:
            schedule.append(dict(attempt_id=f"{case['tree']}_{side}_{method}", tree=case["tree"], side=side, method=method,
                                 expected=case["sites"][int(side == "right")], sites=case["sites"], parked=False,
                                 initial=case["observation_origin"], start=case["route_start"], exit=case["cargo_exit"]))
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "plan.json", dict(catalog=protocol["catalogue"], map=protocol["map"], detector=protocol["detector"],
         adapter=protocol["adapter"], fit=str(args.fit.resolve()), chain=str(args.chain.resolve()),
         schedule=schedule, inputs=inputs, actual_ingress=args.ingress, scope="Physical Gazebo observations at registered stations; no hardware"))
    print(json.dumps(dict(trees=len(cases), attempts=len(schedule))), flush=True)


def execute(args):
    root = args.output.resolve()
    plan = read(root / "plan.json")
    if any(file_hash(Path(p)) != sha for p, sha in plan["inputs"].items()):
        raise ValueError("The frozen experiment implementation or model changed")
    rows, executed = [], 0
    for job in plan["schedule"]:
        name = job["attempt_id"]
        record = root / (name+"_outcome.json")
        if record.is_file():
            rows.append(read(record))
            continue
        if args.limit is not None and executed >= args.limit:
            continue
        run = root / name
        argv = ["bash", str(LAUNCHER), "--catalog", plan["catalog"], "--full-map", plan["map"], "--chain", plan["chain"],
                "--adapter", plan["adapter"], "--visual-fit", plan["detector"], "--site", job["sites"][0], "--context-site", job["sites"][1],
                "--instruction-side", job["side"], "--output", str(run), "--overview-first", "--ik-priority", "--record-video",
                "--record-contacts", "--tight-tracking", "--wood-overlay", "--verify-map-path", "--observed-egress", "--budget", "14",
                "--repark", "--short-straight", "--pregrasp-retry", "--park", *map(str, job["initial"]), "--exit", *map(str, job["exit"]),
                "--active-observe", job["method"]]
        if plan["actual_ingress"]:
            argv += ["--start", *map(str, job["start"])]
        else:
            argv.append("--observe-start")
        if job["method"] == "learned":
            argv += ["--view-fit", plan["fit"]]
        with (root / (name+".log")).open("x") as log:
            child = subprocess.run(argv, cwd=REPO, env=dict(os.environ, APPLE_RL_RMW="rmw_cyclonedds_cpp",
                OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2"), stdout=log, stderr=subprocess.STDOUT, check=False)
        harvest = read(run / "harvest.json") if (run / "harvest.json").exists() else {}
        observe = [e for e in harvest.get("events", []) if e["event"] == "active_view_observed"]
        result = analyze(run, job, child.returncode) | dict(method=job["method"], tree=job["tree"], argv=argv,
            observed_views=len(observe), initial_pair=bool(observe and observe[0]["certified"]),
            moved_before_pair=bool(len(observe) > 1 and observe[-1]["certified"]))
        save(record, result)
        rows.append(result)
        executed += 1
        print(json.dumps({k: result[k] for k in ("attempt_id", "observed_views", "moved_before_pair", "exact_target",
                                                "paired_task_passed", "error")}), flush=True)
    methods = {}
    for name in METHODS:
        items = [r for r in rows if r["method"] == name]
        methods[name] = dict(measured=len(items), status=dict(Counter(r["mission_status"] for r in items)),
                             **{key: sum(r[key] for r in items) for key in ("optical_pair", "exact_target", "moved_before_pair",
                                                                           "single_target_grasp", "paired_task_passed")})
    snapshot = root / f"progress_{len(rows):02d}.json"
    if not snapshot.exists():
        save(snapshot, dict(schedule=len(plan["schedule"]), completed_records=len(rows), methods=methods, records=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parts = parser.add_subparsers(dest="mode", required=True)
    registration = parts.add_parser("freeze")
    for name in ("protocol", "fit", "chain"):
        registration.add_argument("--"+name, type=Path, required=True)
    registration.add_argument("--ingress", action="store_true")
    registration.set_defaults(action=freeze)
    runner = parts.add_parser("run")
    runner.add_argument("--limit", type=int)
    runner.set_defaults(action=execute)
    for part in (registration, runner):
        part.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
