"""Freeze and repeat a same-orchard, unseen-tree repark pilot."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess

from .catalog import file_hash
from .joint_stations import displacement, read, save
from .mobile_batch import LAUNCHER, REPO
from .mobile_map import Grid
from .pair_live import analyze


SCHEMA = "observed-fruit-repark-v1"
OBSERVATION_OFFSET_M = -.28
DEVELOPMENT_TREES = (48, 192)


def freeze(args):
    survey = read(args.survey)
    source = Path(survey["protocol"])
    protocol = read(source)
    grid = Grid.read(Path(protocol["map"]))
    fit = Path(protocol["detector"])/"fit.json"
    inputs = {source: survey["protocol_sha256"], grid.path: protocol["map_sha"][0],
              grid.image_path: protocol["map_sha"][1], Path(protocol["adapter"]): protocol["adapter_sha256"],
              Path(protocol["catalog"]): protocol["catalog_sha256"], fit: protocol["detector_fit_sha256"]}
    if any(file_hash(path) != digest for path, digest in inputs.items()):
        raise ValueError("The frozen orchard survey and runtime inputs disagree")
    by_id = {(job["tree"], f"{job['tree']}_{i}"): pose for job in protocol["jobs"]
             for i, pose in enumerate(job["proposals"])}
    trees, jobs = set(), []
    for row in survey["records"]:
        tree = row["tree"]
        if (tree in trees or tree in DEVELOPMENT_TREES or row["stratum"] != "new_to_both_models" or
                not row["identity_match"] or not row["route_clear"]):
            continue
        recorded = args.survey.parent / row["file"]
        if file_hash(recorded) != row["sha256"]:
            raise ValueError("The registered source image changed")
        prior = by_id[tree, row["id"]]
        if prior["sites"] != row["registered_sites"]:
            raise ValueError("The native pair no longer matches the archive")
        inputs[recorded] = row["sha256"]
        trees.add(tree)
        for side in (("left", "right") if len(trees) % 2 else ("right", "left")):
            jobs.append(dict(attempt_id=row["id"]+"_"+side, tree=tree, sites=prior["sites"], side=side, parked=False,
                             expected=prior["sites"][int(side == "right")], source_view=row["id"],
                             observation=displacement(prior["park"], OBSERVATION_OFFSET_M), exit=prior["exit"]))
    if not jobs:
        raise ValueError("No independent camera-qualified tree in the registered survey")
    code = [Path(__file__), LAUNCHER, *(Path(__file__).with_name(f"{name}.py") for name in
                                      ("mobile_trial", "repark", "repark_planning", "fruit_target")),
            Path(__file__).parents[1] / "task_vla_rollout.py"]
    for path in [args.chain, args.survey, *code]:
        inputs[path] = file_hash(path)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", dict(schema=SCHEMA, scheduled=jobs, trees=sorted(trees),
         catalog=protocol["catalog"], map=protocol["map"], adapter=protocol["adapter"], detector=protocol["detector"],
         chain=str(args.chain.resolve()), inputs={str(path.resolve()): sha for path, sha in inputs.items()},
         scope="Previously surveyed, camera- and map-qualified new trees in same Gazebo orchard. Spawn at offset observation; measure repark and egress. No arm outcome used for selection."))
    print(json.dumps(dict(trees=sorted(trees), attempts=len(jobs))), flush=True)


def execute(args):
    root = args.output.resolve()
    protocol_file = root / "protocol.json"
    plan = read(protocol_file)
    if plan["schema"] != SCHEMA or any(file_hash(Path(path)) != sha for path, sha in plan["inputs"].items()):
        raise ValueError("A registered experiment input changed; do not combine different configurations")
    records = []
    for job in plan["scheduled"]:
        name = job["attempt_id"]
        path = root / (name+"_outcome.json")
        directory = root / name
        if path.exists():
            records.append(read(path))
            continue
        argv = ["bash", str(LAUNCHER), "--catalog", plan["catalog"], "--full-map", plan["map"], "--chain", plan["chain"],
                "--adapter", plan["adapter"], "--visual-fit", plan["detector"], "--site", job["sites"][0],
                "--context-site", job["sites"][1], "--instruction-side", job["side"], "--output", str(directory),
                "--overview-first", "--ik-priority", "--record-video", "--record-contacts", "--tight-tracking", "--wood-overlay",
                "--verify-map-path", "--observed-egress", "--budget", "14", "--repark", "--observe-start",
                "--short-straight", "--pregrasp-retry", "--park", *map(str, job["observation"]), "--exit", *map(str, job["exit"])]
        with (root / (name+".log")).open("x") as log:
            child = subprocess.run(argv, cwd=REPO, env=dict(os.environ, APPLE_RL_RMW="rmw_cyclonedds_cpp",
                OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2"), stdout=log, stderr=subprocess.STDOUT, check=False)
        harvest = read(directory / "harvest.json") if (directory / "harvest.json").exists() else {}
        events = {e["event"] for e in harvest.get("events", [])}
        evidence = analyze(directory, job, child.returncode) | dict(tree=job["tree"], args=argv,
            locked="repark_target_locked" in events, driven="repark_visual_check" in events,
            reacquired="repark_target_reacquired" in events)
        save(path, evidence)
        records.append(evidence)
        print(json.dumps({key: evidence[key] for key in ("attempt_id", "locked", "driven", "reacquired", "paired_task_passed", "error")}), flush=True)
    keys = ("locked", "driven", "reacquired", "single_target_grasp", "paired_task_passed")
    both = {str(tree): sum(row["paired_task_passed"] for row in records if row["tree"] == tree) for tree in plan["trees"]}
    save(root / "summary.json", dict(protocol_sha256=file_hash(protocol_file), scheduled=len(plan["scheduled"]),
         counts={key: sum(row[key] for row in records) for key in keys}, both_commands_passed=sum(v == 2 for v in both.values()),
         successes_per_tree=both, status_counts=dict(Counter(r["mission_status"] for r in records)), attempts=records))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for mode, action in (("freeze", freeze), ("run", execute)):
        cmd = modes.add_parser(mode)
        cmd.add_argument("--output", required=True, type=Path)
        cmd.set_defaults(action=action)
        if mode == "freeze":
            cmd.add_argument("--survey", required=True, type=Path)
            cmd.add_argument("--chain", required=True, type=Path)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
