"""Run registered opposing instructions in separate local simulations."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from .catalog import file_hash
from .joint_stations import read, save
from .mobile_batch import LAUNCHER, REPO, result
from .mobile_map import Grid
from .pair_stations import SCHEMA


def freeze(args):
    roster = read(args.roster)
    protocol_path = Path(roster["protocol"])
    protocol = read(protocol_path)
    grid = Grid.read(Path(protocol["map"]))
    checks = [(protocol_path, roster["protocol_sha256"]), (Path(protocol["catalog"]), protocol["catalog_sha256"]),
              (Path(protocol["adapter"]), protocol["adapter_sha256"]), (Path(protocol["detector"])/"fit.json", protocol["detector_fit_sha256"]),
              (grid.path, protocol["map_sha"][0]), (grid.image_path, protocol["map_sha"][1])]
    if protocol["schema"] != SCHEMA or any(file_hash(p) != sha for p, sha in checks):
        raise ValueError("A registered cohort input changed")
    selected = [j for j in roster["selected"] if args.station is None or j["id"] == args.station]
    if not selected:
        raise ValueError("There is no eligible station in the conditional driving roster")
    if args.anchor is not None:
        if not args.parked_controls or len(selected) != 1 or read(args.anchor)["park"] != selected[0]["park"]:
            raise ValueError("Supply an observed lock and one corresponding parked station")
        checks.append((args.anchor, file_hash(args.anchor)))
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    attempts = []
    for i, job in enumerate(selected):
        evidence = args.roster.parent / "records" / (job["id"]+".json")
        if file_hash(evidence) != roster["record_hashes"][job["id"]]:
            raise ValueError("A checked arm record changed")
        checks.append((evidence, file_hash(evidence)))
        order = ("left", "right") if i % 2 == 0 else ("right", "left")
        for side in order:
            attempts.append(job | dict(attempt_id=f"{job['id']}_{side}", side=side,
                                       expected=job["sites"][int(side == "right")],
                                       parked=args.parked_controls or not job["route_clear"]))
    checks.append((args.chain, file_hash(args.chain)))
    save(args.output / "plan.json", dict(roster_sha256=file_hash(args.roster), roster=str(args.roster.resolve()),
        registered_trees=roster["registration_count"], budget=roster["max_full_angles"], planned=attempts,
        catalog=protocol["catalog"], map=protocol["map"], adapter=protocol["adapter"], detector=protocol["detector"],
        chain=str(args.chain.resolve()), inputs={str(path.resolve()): sha for path, sha in checks},
        parked_control=args.parked_controls,
        visual_anchor=None if args.anchor is None else str(args.anchor.resolve()),
        scope="Asymmetric diagnostic if the nominal plan count is one; not an independent route success rate"))


def same_observation(root, first, second):
    if not first or not second:
        return None
    with np.load(root / first, allow_pickle=False) as actual, np.load(root / second, allow_pickle=False) as opposite:
        if (actual["instruction"].item() == opposite["instruction"].item() or
                not np.array_equal(actual["views"], opposite["views"]) or not np.array_equal(actual["state"], opposite["state"])):
            return None
        return hashlib.sha256(actual["views"].tobytes()+actual["state"].tobytes()).hexdigest()


def analyze(directory, job, code):
    original = result(directory, code)
    harvest_file = directory / "harvest.json"
    harvest = read(harvest_file) if harvest_file.is_file() else {}
    records = harvest.get("events", [])
    by_name = {event["event"]: event for event in records}
    swap = by_name.get("paper_paired_instruction_check", {})
    paired = same_observation(directory, swap.get("actual", {}).get("model_input"), swap.get("alternative", {}).get("model_input"))
    binding = by_name.get("paper_visual_target_bound", {})
    correct_target = binding.get("site") == job["expected"]
    stable_other = by_name.get("paper_non_target_verified", {}).get("stable") is True
    phases = {"stem_contacts_confirmed", "stem_detached_from_tree", "fruit_deposited", "arm_stowed", "vla_task_completed"}
    parked_done = (job["parked"] and original["mission_status"] == "parked_arm_test_succeeded" and code == 0 and
                   phases <= by_name.keys() and original["instrumented"] and not original["contact"]["unexpected_pairs"])
    selected_grasp = phases <= by_name.keys() and stable_other
    passed = bool(paired and swap.get("passed") and correct_target and stable_other and (original["clean_completed"] or parked_done))
    return original | dict(attempt_id=job["attempt_id"], expected_site=job["expected"], chosen_site=binding.get("site"),
                           exact_target=correct_target, same_observation_sha256=paired, instruction_pair=bool(paired and swap.get("passed")),
                           optical_pair="paper_visual_pair_qualified" in by_name, single_target_grasp=selected_grasp,
                           other_fruit_stable=stable_other, paired_task_passed=passed)


def execute(args):
    root = args.output.resolve()
    plan = read(root / "plan.json")
    if any(file_hash(Path(p)) != sha for p, sha in plan["inputs"].items()):
        raise ValueError("Frozen paired-trial inputs changed")
    job = next((j for j in plan["planned"] if j["attempt_id"] == args.attempt), None)
    if job is None:
        raise ValueError("Not an attempt in the frozen plan")
    directory = root / job["attempt_id"]
    if directory.exists():
        raise ValueError("An attempt already ran here; do not overwrite its original evidence")
    argv = ["bash", str(LAUNCHER), "--catalog", plan["catalog"], "--full-map", plan["map"], "--chain", plan["chain"],
            "--adapter", plan["adapter"], "--visual-fit", plan["detector"], "--site", job["sites"][0], "--context-site", job["sites"][1],
            "--instruction-side", job["side"], "--output", str(directory), "--overview-first", "--ik-priority", "--record-video",
            "--tight-tracking", "--record-contacts", "--wood-overlay", "--verify-map-path", "--budget", str(plan["budget"]),
            "--park", *map(str, job["park"])]
    if job["parked"]:
        argv.append("--parked-only")
        if plan.get("visual_anchor") is not None:
            argv += ["--pair-anchor", plan["visual_anchor"]]
    else:
        argv += ["--observed-egress", "--start", *map(str, job["start"]), "--exit", *map(str, job["exit"])]
    start = time.monotonic()
    with (root / (job["attempt_id"]+".log")).open("x") as log:
        child = subprocess.run(argv, cwd=REPO, env=dict(os.environ, APPLE_RL_RMW="rmw_cyclonedds_cpp",
            OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2"), stdout=log, stderr=subprocess.STDOUT, check=False)
    row = analyze(directory, job, child.returncode) | dict(tree=job["tree"], scope="parked" if job["parked"] else "mobile",
                           stratum=job["stratum"], side=job["side"], seconds=time.monotonic()-start, invocation=argv)
    save(root / (job["attempt_id"]+"_outcome.json"), row)
    print(json.dumps({k: row[k] for k in ("attempt_id", "instruction_pair", "exact_target", "single_target_grasp", "paired_task_passed", "error")}), flush=True)


def score(args):
    root = args.output.resolve()
    plan = read(root / "plan.json")
    records, missing = [], []
    for job in plan["planned"]:
        file = root / (job["attempt_id"]+"_outcome.json")
        if file.is_file():
            records.append(read(file))
        else:
            missing.append(job["attempt_id"])
    summary = dict(plan_sha256=file_hash(root / "plan.json"), planned=len(plan["planned"]), measured=len(records), unavailable=missing,
                   status_counts=dict(Counter(r["mission_status"] for r in records)),
                   counts={key: sum(r[key] for r in records) for key in ("optical_pair", "instruction_pair", "exact_target", "single_target_grasp", "paired_task_passed")},
                   members=records)
    if not missing:
        save(root / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "members"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, fn in (("freeze", freeze), ("run", execute), ("score", score)):
        command = modes.add_parser(mode)
        command.add_argument("--output", type=Path, required=True)
        command.set_defaults(fn=fn)
        if mode == "freeze":
            command.add_argument("--roster", type=Path, required=True)
            command.add_argument("--chain", type=Path, required=True)
            command.add_argument("--parked-controls", action="store_true", help="Repeat both instructions with no driving")
            command.add_argument("--station", help="A pre-registered station for a separate diagnostic")
            command.add_argument("--anchor", type=Path, help="Measured pair lock from an earlier visual episode")
        if mode == "run":
            command.add_argument("--attempt", required=True)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
