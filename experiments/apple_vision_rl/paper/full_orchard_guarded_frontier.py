"""Drive certified original-route plans serially and fit only independently audited clips."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

from .approach_capture import fingerprints, require_hashes
from .full_orchard_batch_receipt import dataset_paths, verify
from .full_orchard_campaign import isolated_command
from .full_orchard_collect import MIN_FREE_BYTES, load_plan
from .full_orchard_dataset import build
from .full_orchard_fixed_holdout import compare, freeze
from .joint_stations import read, save


def inspect_receipt(path):
    digest = read(path)
    require_hashes(digest["inputs"])
    ledger = Path(digest["ledger"])
    if digest["inputs"].get(str(ledger)) != fingerprints([ledger])[str(ledger)]:
        raise ValueError("The independently verified digest must pin the exact ledger")
    data = read(ledger)
    paths = dataset_paths(data)
    summary = digest["summary"]
    if (len(paths) != summary["complete_route_demos"] or
            len({site for site, _ in paths.values()}) != summary["original_fruit"] or
            sum(n for _, n in paths.values()) != summary["labeled_actions"] or
            summary["partial"] != data["summary"]["partial_samples"]):
        raise ValueError("The independent audit and sample ledger disagree")
    return digest, ledger, data, paths


def has_training_additions(data, split):
    reserved = {row["tree"] for role in ("validation", "test") for row in split["groups"][role]}
    seen = {row["path"] for role in split["groups"].values() for row in role}
    return any(sample["path"] not in seen for row in data["sites"].values()
               if row["tree"] not in reserved for sample in row["full_route"])


def fit_verified(snapshot, previous_split, previous_fit, output):
    _, ledger, data, _ = inspect_receipt(snapshot)
    split = read(previous_split)
    require_hashes(split["inputs"])
    if not has_training_additions(data, split):
        print("No newly audited full-route records outside the fixed holdout trees; no training started.", flush=True)
        return False
    output.mkdir(parents=True, exist_ok=False)
    next_split, next_fit = output/"split_fixed.json", output/"fit_fixed"
    freeze(previous_split, ledger, next_split)
    env = dict(os.environ)
    for key in ("PYTHONPATH", "LD_LIBRARY_PATH"):
        env.pop(key, None)
    subprocess.run(["bash", "experiments/apple_vision_rl/paper/run_full_orchard.sh", "fit-adjacent",
                    "--protocol", str(next_split), "--output", str(next_fit), "--steps", "512"],
                   check=True, env=env)
    compare(previous_fit, next_fit, output/"fixed_comparison.json")
    return True


def run(a):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("99", "1"):
        raise RuntimeError("Coordinate only local, serial Gazebo research passes")
    route = a.campaign/"fixed_route.json"
    frontier = read(a.frontier)
    current = a.snapshot
    history, _, _, paths = inspect_receipt(current)
    runs = [Path(r) for r in history["runs"]]
    complete = {site for site, _ in paths.values()}
    inputs = history["inputs"] | frontier["inputs"] | fingerprints(
        [current, a.frontier, a.coverage, a.wood, route, a.fixed_plugin, a.brake_plugin, Path(__file__)])
    checked = []
    owned = set()
    for stage in frontier["passes"]:
        plan = Path(stage["plan"])
        spec, sites = load_plan(plan, allow_unloading=True)
        if sites != stage["sites"] or fingerprints([plan]) != stage["inputs"] or owned.intersection(sites):
            raise ValueError("Use only approved distinct plans from this signed orchard frontier")
        owned.update(sites)
        checked.append((plan, sites))
        inputs |= spec["inputs"] | fingerprints([plan])
    require_hashes(inputs)
    a.output.mkdir(parents=True, exist_ok=False)
    registered = a.output/"registration.json"
    save(registered, dict(inputs=inputs, initial_snapshot=str(current), planned_sites=sorted(owned),
                         scope="Verified native plans. Captures and route completion still need independent evidence."))
    outcomes, failures = [], 0
    for i, (plan, sites) in enumerate(checked, 1):
        if shutil.disk_usage(a.output).free < MIN_FREE_BYTES:
            raise RuntimeError("Stop before exhausting the local capture disk")
        if complete.intersection(sites):
            outcomes.append(dict(sites=sites, status="recorded_before_pass_requires_requalification", plan=str(plan)))
            continue
        case = a.output/f"pass_{i:03d}"
        case.mkdir()
        capture = case/"capture"
        result = isolated_command("full_orchard_terminal_guard", 94, ["--plan", plan, "--wood", a.wood,
            "--output", capture, "--fixed-plugin", a.fixed_plugin, "--brake-plugin", a.brake_plugin])
        raw = capture/"mission.json"
        status = read(raw)["status"] if raw.is_file() else "missing_termination"
        audit = case/"verified_snapshot.json"
        try:
            if status not in ("failed", "complete_route"):
                raise ValueError(f"No authentic terminal mission: {status}")
            ledger = case/"ledger.json"
            build(a.coverage, [*runs, capture], ledger)
            summary = verify(current, ledger, route, [capture], audit)
        except (OSError, ValueError) as error:
            outcome = dict(status="independent_audit_failed", sites=sites, plan=str(plan), reason=str(error),
                           returncode=result.returncode)
            save(case/"outcome.json", outcome)
            outcomes.append(outcome)
            failures += 1
        else:
            current = audit
            runs.append(capture)
            complete.update(summary["new_sites"])
            outcome = dict(status=status, sites=sites, plan=str(plan), verified_snapshot=str(current),
                           summary=summary, returncode=result.returncode)
            save(case/"outcome.json", outcome)
            outcomes.append(outcome)
            failures = failures+1 if status == "failed" else 0
        print(json.dumps(outcomes[-1]), flush=True)
        if failures >= 2:
            break
    summary = dict(inputs=inputs | fingerprints([registered, current]), attempts=outcomes,
                   latest_verified_snapshot=str(current), pending=sorted(owned-complete),
                   stopped_for_failure_review=failures >= 2,
                   scope="Pending means not yet observed through a complete physical simulation route.")
    save(a.output/"campaign_receipt.json", summary)
    fit_verified(current, a.previous_split, a.previous_fit, a.output/"training")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit, drive = commands.add_parser("fit"), commands.add_parser("run")
    for p in (fit, drive):
        for name in ("snapshot", "previous-split", "previous-fit", "output"):
            p.add_argument("--"+name, type=lambda s: Path(s).resolve(), required=True)
    for name in ("campaign", "frontier", "coverage", "wood", "fixed-plugin", "brake-plugin"):
        drive.add_argument("--"+name, type=lambda s: Path(s).resolve(), required=True)
    a = parser.parse_args()
    if a.command == "fit":
        fit_verified(a.snapshot, a.previous_split, a.previous_fit, a.output)
    else:
        run(a)
