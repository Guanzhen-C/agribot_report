"""Repeat a fixed-site paired Gazebo comparison without training on its outcomes."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess

from .catalog import file_hash
from .joint_stations import read, save
from .mobile_batch import LAUNCHER, REPO, contact_data
from .mobile_map import Grid


ORDER = ("native", "distance_rule", "distance_rule", "native")
PHASES = ("PREGRASP", "ADVANCE", "CLOSE", "DETACH", "RETREAT", "MOVE_TO_TRAY", "RELEASE", "STOW", "FINISH")


def checked_outcome(directory, code, site):
    mission_path, harvest_path = (directory / name for name in ("mission.json", "harvest.json"))
    mission = read(mission_path) if mission_path.is_file() else {}
    harvest = read(harvest_path) if harvest_path.is_file() else {}
    events = harvest.get("events", [])
    actions = [event for event in events if event["event"] == "task_action_executed"]
    target = next((event["model"] for event in events if event["event"] == "paper_visual_target_bound" and
                   event["site"] == site), None)
    proof = [next((i for i, e in enumerate(events) if e["event"] == event and e.get("model", target) == target), -1)
             for event in ("stem_contacts_confirmed", "stem_detached_from_tree", "released_fruit_position",
                           "fruit_deposited", "arm_stowed", "vla_task_completed")]
    task = events[proof[-1]] if proof[-1] >= 0 else {}
    corrections = [dict(e) for e in events if e["event"] == "paper_approach_timing" and e["authorized"]]
    contacts = contact_data(directory / "base_contacts.jsonl")
    topics = mission.get("manifest", {}).get("mobile_research", {}).get("contact_topics", [])
    complete = bool(code == 0 and mission.get("status") == "parked_arm_test_succeeded" and
        bool(target) and mission.get("harvested") == [target] and tuple(a["action"] for a in actions) == PHASES and
        all(a["model"] == target for a in actions) and proof[0] >= 0 and
        all(a < b for a, b in zip(proof, proof[1:])) and task.get("scripted_demonstration") is False)
    checked = bool(topics) and set(topics) == set(contacts["sensor_topics"])
    return dict(directory=str(directory), exit_code=code, complete=complete, checked_chassis_topics=checked,
                complete_without_unexpected_chassis_pairs=complete and checked and not contacts["unexpected_pairs"],
                actions=[a["action"] for a in actions], corrections=corrections, model=target,
                status=mission.get("status", "startup_failed"), error=mission.get("error"), contact=contacts,
                proof={str(p): file_hash(p) for p in (mission_path, harvest_path) if p.is_file()})


def run(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    grid = Grid.read(args.full_map)
    source = [args.catalog, grid.path, grid.image_path, args.chain, args.adapter, args.visual_fit / "fit.json",
              LAUNCHER, Path(__file__), *[Path(__file__).with_name(name) for name in
                  ("mobile_trial.py", "timing_runtime.py", "timing_cues.py")]]
    hashes = {str(p.resolve()): file_hash(p) for p in source}
    base = ["bash", str(LAUNCHER), "--parked-only", "--overview-first", "--ik-priority", "--record-contacts",
            "--record-video", "--wood-overlay", "--verify-map-path", "--pregrasp-retry", "--budget", "14",
            "--site", args.site, "--park", *map(str, args.park), "--diagnostic-overview-yaw", str(args.camera_yaw)]
    for name in ("catalog", "full_map", "chain", "adapter", "visual_fit"):
        base += ["--"+name.replace("_", "-"), str(getattr(args, name).resolve())]
    trials = []
    for i, method in enumerate(ORDER):
        directory = root / f"{i+1:02d}_{method}"
        command = base + ["--output", str(directory)]
        if method == "distance_rule":
            command += ["--timing-variant", method]
        trials.append(dict(directory=str(directory), method=method, command=command))
    save(root / "plan.json", dict(trials=trials, inputs=hashes,
        endpoint="Vision bound one orchard fruit; full approach, fresh bilateral contact, tray and stow; no driving.",
        comparison="One diagnostic park, two launches per method in fixed order; no scene or policy change between them."))
    env = dict(os.environ, APPLE_RL_RMW="rmw_cyclonedds_cpp", OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2")
    results = []
    for row in trials:
        if any(file_hash(Path(p)) != val for p, val in hashes.items()):
            raise ValueError("A frozen arm comparison input changed")
        directory = Path(row["directory"])
        with directory.with_suffix(".log").open("x") as log:
            done = subprocess.run(row["command"], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        result = row | checked_outcome(directory, done.returncode, args.site)
        results.append(result)
        save(directory.with_suffix(".json"), result)
        print(json.dumps({key: result[key] for key in ("method", "status", "complete", "error")}), flush=True)
    save(root / "summary.json", dict(trials=results, scheduled=dict(Counter(ORDER)), completed=dict(
        Counter(row["method"] for row in results if row["complete"]))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "full-map", "chain", "adapter", "visual-fit", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--site", required=True)
    parser.add_argument("--park", type=float, nargs=3, required=True)
    parser.add_argument("--camera-yaw", type=float, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
