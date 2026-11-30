"""Record reproducible, physics-verified episodes for the research orchard only."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

from .catalog import file_hash, make_catalog, near_pose
from ..orchard_data import PAPER_OVERVIEW_POSE


EXPERIMENT = Path(__file__).resolve().parents[1]
EVIDENCE = ("vla_target_selected", "stem_contacts_confirmed", "stem_detached_from_tree",
            "retreat_selected", "released_fruit_position", "fruit_deposited", "arm_stowed", "vla_task_completed")


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    temp.replace(path)


def prepare(args):
    root = args.output.resolve()
    catalog = make_catalog(args.source.resolve(), args.anchors.resolve(), args.wood_cache.resolve(), args.seed)
    root.mkdir(parents=True, exist_ok=False)
    save(root / "catalog.json", catalog)
    print(json.dumps(catalog["counts"]), flush=True)


@contextmanager
def simulation_slot():
    # Trials share loopback ROS domain 96 and must never run together.
    lock = Path(tempfile.gettempdir()) / f"agribot-apple-paper-{os.getuid()}.lock"
    with lock.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another orchard research capture is running") from error
        yield


def verified_sequence(episode, expected_site, returncode, *, teacher):
    mission = read(episode / "mission.json")
    success = "demonstration_captured" if teacher else "parked_arm_test_succeeded"
    if returncode or mission["status"] != success:
        raise RuntimeError(mission.get("error", "Gazebo did not finish the harvest"))
    harvest = read(episode / "harvest.json")
    paired = mission["manifest"].get("paper_context_site") is not None
    selection = EVIDENCE[0] if paired else "paper_target_preselected"
    model = None
    remaining = iter((selection, *EVIDENCE[1:]))
    expected = next(remaining)
    for event in harvest["events"]:
        if event["event"] != expected:
            continue
        if expected == selection:
            if event["site"] != expected_site:
                raise RuntimeError("Selected fruit disagrees with the catalogue target")
            model = event["model"]
        elif expected != "arm_stowed" and event.get("model") != model:
            raise RuntimeError("Contact or deposit evidence is for a different fruit")
        if expected == "vla_task_completed" and event.get("scripted_demonstration") is not teacher:
            raise RuntimeError("The executed policy differs from the experiment's declared mode")
        expected = next(remaining, None)
    if expected is not None:
        raise RuntimeError(f"Demonstration lacks ordered evidence: {expected}")
    if mission["harvested"] != [model] or harvest["harvested"] != [model]:
        raise RuntimeError("The episode did not deposit exactly the expected fruit")
    proposals = [(e["step"], e["action"]) for e in harvest["events"] if e["event"] == "task_policy_step"
                 and e["policy"] == ("MoveIt demonstration" if teacher else "SmolVLA") and e["accepted"]]
    execution = [(e["step"], e["action"]) for e in harvest["events"] if e["event"] == "task_action_executed"]
    if not execution or proposals != execution or [step for step, _ in execution] != list(range(len(execution))):
        raise RuntimeError("Some labeled decisions were not executed")
    park = next(event for event in harvest["events"] if event["event"] == "paper_parking_observed")
    return paired, harvest, park, execution


def verified_episode(episode, expected_site, returncode):
    paired, _, park, execution = verified_sequence(episode, expected_site, returncode, teacher=True)
    task = episode / "whole_task"
    with np.load(task / "demonstration.npz", allow_pickle=False) as demo:
        action_count = len(demo["actions"])
        if (demo["selected_site"].item() != expected_site or action_count != len(execution) or
                len(demo["views"]) != action_count or len(demo["state"]) != action_count):
            raise RuntimeError("Camera/feedback and action labels do not match")
    raw = sorted((task / "raw").glob("step_*.npz"))
    if [path.name for path in raw] != [f"step_{i:02d}.npz" for i in range(action_count)]:
        raise RuntimeError("Some decision steps lack synchronized raw frames")
    return dict(status="accepted", mode="paired" if paired else "single_site_teacher",
                steps=action_count, actual_base_in_world=park["base_in_world"],
                data=str(task / "demonstration.npz"), raw=str(task / "raw"))


def execute_trial(root, catalog, row, trial, index, offset, *, chain_weights=None, chain_budget=6, adapter=None):
    destination = root / "episodes" / row["site"]
    destination.mkdir(parents=True, exist_ok=True)
    attempt = 1
    while (destination / f"pose_{index:02d}_{attempt:02d}").exists() or (destination / f"pose_{index:02d}_{attempt:02d}.log").exists():
        attempt += 1
    episode = destination / f"pose_{index:02d}_{attempt:02d}"
    target = (["--paper-target", row["site"]] if trial["context"] is None else
              ["--paper-pair", row["site"], trial["context"]])
    policy = ["--record-vla-task"] if adapter is None else ["--vla-task-adapter", str(adapter)]
    command = ["bash", str(EXPERIMENT / "run_full_local.sh"), "--source", catalog["source"],
               "--output", str(episode), "--arm-only", *policy, *target,
               "--park-pose", *map(str, trial["park"]), "--test-offset-mm", str(offset),
               "--training-wood-cache", catalog["wood_cache"]]
    if chain_weights is not None:
        if trial["context"] is not None or offset != 0:
            raise ValueError("Chain-guided demonstrations use one annotated target and no injected offset")
        command += ["--paper-chain-weights", str(chain_weights), "--paper-chain-budget", str(chain_budget)]
    started = time.monotonic()
    env = dict(os.environ, APPLE_RL_ROS_DOMAIN="96", ROS_LOG_DIR=str(episode / "ros_logs"))
    log = episode.with_suffix(".log")
    with log.open("x") as stream:
        process = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
    result = dict(candidate_index=index, park=trial["park"], context=trial["context"], offset_mm=offset,
                  episode=str(episode), log=str(log), wall_duration_s=round(time.monotonic()-started, 2))
    try:
        if adapter is None:
            result.update(verified_episode(episode, row["site"], process.returncode))
        else:
            _, _, park, executed = verified_sequence(episode, row["site"], process.returncode, teacher=False)
            result.update(status="accepted", mode="live_smolvla", actual_base_in_world=park["base_in_world"],
                          steps=len(executed))
    except (OSError, ValueError, KeyError, RuntimeError, StopIteration) as error:
        result.update(status="rejected", reason=str(error) or "Missing required feedback")
    return result


def update_progress(root, catalog, records):
    states = dict(Counter(records.get(row["site"], {}).get("status", "pending") for row in catalog["sites"]))
    counts = dict(Counter(row["split"] for row in records.values() if row["status"] == "accepted"))
    save(root / "coverage.json", dict(total=catalog["counts"]["total"], status=states,
                                      accepted_by_split=counts, sites=records))


def record(args):
    root = args.output.resolve()
    catalog = read(root / "catalog.json")
    if catalog["camera_in_base"] != list(PAPER_OVERVIEW_POSE):
        raise RuntimeError("The fixed camera changed since the catalogue was prepared; start a fresh dataset")
    for filename, digest in catalog["fingerprints"].items():
        if file_hash(Path(filename)) != digest:
            raise RuntimeError(f"The catalog input changed: {filename}. Use a fresh output directory.")
    selected = set(args.site)
    by_site = {row["site"]: row for row in catalog["sites"]}
    if selected - by_site.keys():
        raise ValueError("One or more fruit IDs are absent from the catalogue")
    if args.context is not None:
        target, = selected
        if (args.context == target or args.context not in by_site or
                by_site[args.context]["split"] != by_site[target]["split"]):
            raise ValueError("A manual context must be a different fruit from the same split")
    coverage = root / "coverage.json"
    with simulation_slot():
        if (root / "splits.json").exists():
            raise RuntimeError("This cohort is frozen; capture into a new dataset instead")
        records = read(coverage)["sites"] if coverage.is_file() else {}
        update_progress(root, catalog, records)
        visited = 0
        for row in catalog["sites"]:
            site = row["site"]
            if (selected and site not in selected) or (args.split and row["split"] != args.split):
                continue
            previous = records.get(site)
            if previous and (previous["status"] == "accepted" or args.park_pose is None and
                    (previous["status"] == "unplanned" or previous["status"] == "rejected" and not args.retry_failed)):
                continue
            if args.limit is not None and visited >= args.limit:
                break
            visited += 1
            entry = records.setdefault(site, dict(site=site, tree=row["tree"], split=row["split"], attempts=[]))
            attempted = {trial["candidate_index"] for trial in entry["attempts"]}
            available = [(i, candidate) for i, candidate in enumerate(row["candidates"]) if i not in attempted]
            if args.park_pose is not None:
                index = max({len(row["candidates"])-1, *attempted}) + 1
                available = [(index, dict(park=args.park_pose, context=args.context))]
            for index, trial in available[:args.max_poses]:
                if shutil.disk_usage(root).free < 2*(1 << 30):
                    raise RuntimeError("Less than 2 GiB free in the research output volume; stopping before the next trial")
                offset = (0, 4, -4, 8, -8)[(row["tree"]+row["within_tree"]) % 5]
                result = execute_trial(root, catalog, row, trial, index, offset)
                if args.park_pose is not None:
                    result["manual_parking"] = True
                entry["attempts"].append(result)
                entry["status"] = result["status"]
                update_progress(root, catalog, records)
                info = {"site": site, "split": row["split"], "candidate": index, "status": result["status"],
                        "wall_duration_s": result["wall_duration_s"]}
                if "reason" in result:
                    info["reason"] = result["reason"]
                print(json.dumps(info), flush=True)
                if result["status"] == "accepted":
                    break
            if not row["candidates"] and args.park_pose is None:
                entry.update(status="unplanned", reason="No coarse parking/camera pair in initial sample grid")
                update_progress(root, catalog, records)
                print(json.dumps({"site": site, "status": "unplanned"}), flush=True)


def park_xy_yaw(base):
    px, py, _, x, y, z, w = base
    return [px, py, math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))]


def make_splits(catalog, records):
    accepted = {site: next(trial for trial in row["attempts"] if trial["status"] == "accepted")
                for site, row in records.items() if row["status"] == "accepted"}
    train, validation, held_tree, held_pose = [], [], [], []
    known = [park_xy_yaw(accepted[row["site"]]["actual_base_in_world"]) for row in catalog["sites"]
             if row["site"] in accepted and row["split"] == "train" and accepted[row["site"]].get("mode") == "paired"]
    for row in catalog["sites"]:
        site, split, candidates = row["site"], row["split"], row["candidates"]
        candidates = [candidate for candidate in candidates if candidate["context"] is not None]
        demo = accepted.get(site)
        if demo is not None and demo.get("mode") != "paired":
            demo = None
        if split == "test_unseen_tree":
            held_tree.append(dict(site=site, tree=row["tree"], candidate=candidates[0] if candidates else None))
        elif demo is not None:
            (train if split == "train" else validation).append(demo["data"])
        if split == "train" and demo is not None:
            base = park_xy_yaw(demo["actual_base_in_world"])
            for candidate in candidates:
                alternative = candidate["park"]
                delta_xy = math.dist(alternative[:2], base[:2])
                delta_yaw = abs(math.remainder(alternative[2]-base[2], math.tau))
                if delta_xy <= .35 and delta_yaw <= .55 and not any(near_pose(alternative, prior) for prior in known):
                    held_pose.append(dict(site=site, tree=row["tree"], training_pose=base, candidate=candidate,
                                          nominal_delta_m=delta_xy, nominal_delta_yaw_rad=delta_yaw))
                    break
    return dict(train=train, validation=validation, test_unseen_tree=held_tree, test_unseen_pose=held_pose)


def export_splits(args):
    root = args.output.resolve()
    catalogue = root / "catalog.json"
    coverage = root / "coverage.json"
    frozen = root / "splits.json"
    # Keep the hash and split on the same coverage snapshot even if another capture is requested.
    with simulation_slot():
        if frozen.exists():
            raise FileExistsError("The split is already frozen. Start a fresh dataset to avoid mixing test results.")
        splits = make_splits(read(catalogue), read(coverage)["sites"])
        save(frozen, dict(catalog_sha256=file_hash(catalogue), coverage_sha256=file_hash(coverage), **splits))
    print(json.dumps({name: len(rows) for name, rows in splits.items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    init = sub.add_parser("prepare", help="Index every rendered orchard fruit and potential parking pose")
    init.add_argument("--source", type=Path, required=True)
    init.add_argument("--anchors", type=Path, required=True)
    init.add_argument("--wood-cache", type=Path, required=True)
    init.add_argument("--seed", type=int, default=20261120)
    init.set_defaults(run=prepare)
    capture = sub.add_parser("record", help="Capture one verified episode per fruit, preserving failed attempts")
    capture.add_argument("--site", action="append", default=[], help="Limit the trial to this exact ID; repeatable")
    capture.add_argument("--split", choices=("train", "validation", "test_unseen_tree"))
    capture.add_argument("--limit", type=int, help="Limit the number of new fruit IDs for a pilot")
    capture.add_argument("--max-poses", type=int, default=3, choices=range(1, 9))
    capture.add_argument("--retry-failed", action="store_true", help="Try remaining candidate poses for rejected fruit")
    capture.add_argument("--park-pose", type=float, nargs=3, metavar=("X", "Y", "YAW"),
                         help="Use one explicit parking pose with an exact --site ID")
    capture.add_argument("--context", help="Optional visual context site for a manual parking pose")
    capture.set_defaults(run=record)
    export = sub.add_parser("export", help="Freeze training, validation, and held-out online trials")
    export.set_defaults(run=export_splits)
    for command in (init, capture, export):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "record" and args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.action == "record":
        if args.park_pose is not None and (len(args.site) != 1 or not all(map(math.isfinite, args.park_pose))):
            parser.error("--park-pose requires one --site and a finite pose")
        if args.context is not None and args.park_pose is None:
            parser.error("--context requires --park-pose")
    args.run(args)


if __name__ == "__main__":
    main()
