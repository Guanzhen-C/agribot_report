"""Execute every pre-screened orchard trial in its own local Gazebo process."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import subprocess
import time

from .catalog import file_hash
from .joint_stations import read, save
from .mobile_map import Grid


REPO = Path(__file__).resolve().parents[3]
LAUNCHER = Path(__file__).with_name("run_mobile_trial.sh")


def is_unexpected(pair):
    mounted = [p.startswith("hil_ackermann::") for p in pair]
    if sum(mounted) != 1:
        return False
    index = mounted.index(True)
    body, outside = pair[index], pair[1-index]
    if outside.startswith("harvest_apple_") and "cargo_" in body:
        return False
    return not (outside.endswith("::ground_collision") and "_wheel_link::" in body)


def contact_data(file):
    if not file.is_file():
        return dict(messages=0, sensor_topics=[], unexpected_pairs=[], unexpected_messages=0)
    events = [json.loads(line) for line in file.read_text().splitlines()]
    bad = [row for row in events if any(is_unexpected(p) for p in row["pairs"])]
    names = sorted({tuple(sorted(p)) for row in bad for p in row["pairs"] if is_unexpected(p)})
    return dict(messages=len(events), sensor_topics=sorted({row["topic"] for row in events}),
                unexpected_pairs=names, unexpected_messages=len(bad))


def result(run_dir, exit_code):
    file, arm = run_dir / "mission.json", run_dir / "harvest.json"
    mission = read(file) if file.is_file() else {}
    harvest = read(arm) if arm.is_file() else {}
    contacts = contact_data(run_dir / "base_contacts.jsonl")
    mobile = mission.get("manifest", {}).get("mobile_research", {})
    expected_topics = mobile.get("contact_topics", [])
    monitored = bool(expected_topics) and set(expected_topics) == set(contacts["sensor_topics"])
    arrival = [e for e in mission.get("events", []) if e["event"] == "mobile_leg_observed"]
    cargo = [e for e in mission.get("events", []) if e["event"] == "mobile_cargo_verified"]
    clear = [n["phase"] for n in mission.get("navigation", []) if n.get("path_map_clear") is True]
    expected = [] if mobile.get("observe_start") else ["mobile_to_pickup"]
    tags = [e["event"] for e in mission.get("events", [])]
    if mobile.get("active_observe"):
        expected.extend(f"mobile_observe_{i+1}" for i in range(tags.count("active_view_move_decision")))
    if mobile.get("repark") and "repark_stationary_selected" not in tags:
        expected.append("mobile_repark")
    expected.append("mobile_with_cargo")
    evidence = {event["event"] for event in harvest.get("events", [])}
    complete = (exit_code == 0 and mission.get("status") == "mobile_cargo_succeeded" and
                [e["phase"] for e in arrival] == expected and clear == expected and
                any(event["inside"] for event in cargo) and
                {"stem_contacts_confirmed", "stem_detached_from_tree", "fruit_deposited", "arm_stowed",
                 "vla_task_completed"} <= evidence)
    return dict(exit_code=exit_code, mission_status=mission.get("status", "startup_failed"),
                completed=complete, instrumented=monitored, clean_completed=complete and monitored and not contacts["unexpected_pairs"],
                error=mission.get("error"), measured_legs=arrival, contact=contacts,
                flight_log=str(file), arm_log=str(arm))


def run(args):
    roster_path = args.roster.resolve()
    roster = read(roster_path)
    model_paths = {"chain": args.chain.resolve(), "adapter": args.adapter.resolve()}
    planned = roster["selected"]
    if len({job["tree"] for job in planned}) != len(planned) or not planned:
        raise ValueError("Expected a nonempty roster of distinct pre-screened trees")
    for job in planned:
        if not re.fullmatch(r"[A-Za-z0-9_]+", job["site"]):
            raise ValueError("Invalid fruit identifier")
        if file_hash(roster_path.parent / "records" / f"{job['site']}.json") != job["arm_record_sha256"]:
            raise ValueError("A pre-screened measured record has changed")
    source_protocol = Path(roster["protocol"])
    catalog_file = Path(roster["catalog"])
    if file_hash(source_protocol) != roster["protocol_sha256"] or file_hash(catalog_file) != roster["catalog_sha256"]:
        raise ValueError("The declared orchard or station protocol has changed")
    protocol = read(source_protocol)
    grid = Grid.read(Path(roster["full_map"]))
    if (file_hash(grid.path), file_hash(grid.image_path)) != (protocol["map_yaml_sha256"], protocol["map_image_sha256"]):
        raise ValueError("Native map changed since the registered station screening")
    adaptation = model_paths["adapter"].parent / "adaptation.json"
    if not adaptation.is_file():
        raise ValueError("Supply the archived adapter with its training ledger")
    model_ledger = read(adaptation)
    seen_sites = set(model_ledger["training_fruit"]) | set(model_ledger["holdout_fruit"])
    seen_trees = {item["tree"] for item in read(catalog_file)["sites"] if item["site"] in seen_sites}
    if seen_trees & {item["tree"] for item in planned}:
        raise ValueError("A live trial tree overlaps the adapter training or validation ledger")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    settings = dict(roster=str(roster_path), roster_sha256=file_hash(roster_path), scheduled=planned,
                    budget=6, simulation="local Gazebo; no physical vehicle", qos_transport="rmw_cyclonedds_cpp",
                    wood_overlay=True, map_path_validation=True, tight_tracking=True, overview_first=True,
                    observed_egress=args.observed_egress,
                    adapter_ledger_sha256=file_hash(adaptation), adapter_recorded_training_validation_trees=sorted(seen_trees),
                    ik_priority=True, videos=args.video, models={name: dict(path=str(path), sha256=file_hash(path))
                                                                  for name, path in model_paths.items()})
    save(args.output / "batch.json", settings)
    env = dict(os.environ, APPLE_RL_RMW="rmw_cyclonedds_cpp", OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2")
    outcomes = []
    for job in planned:
        directory = args.output / job["site"]
        invocation = ["bash", str(LAUNCHER), "--catalog", roster["catalog"], "--full-map", roster["full_map"],
                      "--chain", str(model_paths["chain"]), "--adapter", str(model_paths["adapter"]),
                      "--output", str(directory), "--site", job["site"], "--overview-first", "--ik-priority",
                      "--tight-tracking", "--record-contacts", "--wood-overlay", "--verify-map-path", "--budget", "6"]
        for name in ("start", "park", "exit"):
            invocation += ["--"+name, *map(str, job[name])]
        if args.video:
            invocation.append("--record-video")
        if args.observed_egress:
            invocation.append("--observed-egress")
        before = time.monotonic()
        with (args.output / f"{job['site']}.log").open("x") as log:
            child = subprocess.run(invocation, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        row = dict(site=job["site"], tree=job["tree"], wall_elapsed_sec=time.monotonic()-before,
                   **result(directory, child.returncode))
        save(args.output / f"{job['site']}_outcome.json", row)
        outcomes.append(row)
        print(json.dumps({k: row[k] for k in ("site", "tree", "clean_completed", "mission_status", "error")}), flush=True)
    counts = Counter(row["mission_status"] for row in outcomes)
    summary = dict(population=len(roster["eligibility"]), eligible_before_execution=roster["eligible_trees"],
                   scheduled=len(planned), complete=sum(r["completed"] for r in outcomes),
                   observed_without_unexpected_contact=sum(r["clean_completed"] for r in outcomes),
                   counts=dict(counts), outcomes=outcomes,
                   note="This is a conditional live cohort. The poses were selected by static route and arm checks.")
    save(args.output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("roster", "chain", "adapter", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--observed-egress", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
