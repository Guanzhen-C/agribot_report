"""Acquire measured grasp-boundary demonstrations on a frozen, tree-disjoint roster."""

import argparse
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess

from .catalog import file_hash
from .collect import EXPERIMENT, park_xy_yaw, read, save, simulation_slot, verified_episode, verified_sequence
from .joint_stations import WOOD_BAND, footprint_rectangle
from .mobile_map import Grid
from .paired_collect import shifted


SCHEMA = "grip-boundary-capture-v1"
SPLITS = ("train", "calibration", "test")
FULL = [1, 1, 1, 1]


def candidates(repeats, joint, cat_hash):
    repeat_plan, joint_plan = (read(p / "protocol.json") for p in (repeats, joint))
    if repeat_plan["catalog_sha256"] != cat_hash or joint_plan["catalog_sha256"] != cat_hash:
        raise ValueError("Candidate ledgers do not use the declared native orchard catalog")
    rows = []
    for job in repeat_plan["jobs"]:
        path = repeats / "records" / (job["id"]+".json")
        if not path.is_file():
            continue
        result = read(path)
        if any(result[k] != v for k, v in job.items()):
            raise ValueError(f"Repeated geometry record changed: {path}")
        passes = sum(p["labels"] == FULL for p in result["probes"])
        if passes:
            rows.append(dict(site=job["site"], tree=job["tree"], park=park_xy_yaw(job["base"]), route_clear=False,
                             native_split=job["split"], passes=passes, proof=str(path.resolve()), nominal_id=job["id"]))
    for job in joint_plan["jobs"]:
        path = joint / "arm_assessment/records" / (job["site"]+".json")
        if not path.is_file():
            continue
        result = read(path)
        if (result["site"], result["tree"]) != (job["site"], job["tree"]):
            raise ValueError(f"Joint station record changed: {path}")
        for pos in sorted({o["pos"] for o in result["outcomes"].values() if o["arm_plan"]}):
            park = job["poses"][pos]
            rows.append(dict(site=job["site"], tree=job["tree"], park=park["park"], route_clear=park["route_clear"],
                             native_split=job["catalog_split"], passes=1, proof=str(path.resolve()), nominal_id=f"{job['site']}_{pos}"))
    return rows, joint_plan


def freeze(args):
    cat = read(args.catalogue)
    plants = {r["site"]: r["tree"] for r in cat["sites"]}
    prior, immutable_trees = read(args.prior), set(args.exclude_tree)
    immutable_trees.update(plants[name] for name in prior["training_fruit"]+prior["holdout_fruit"] if name in plants)
    cat_hash = file_hash(args.catalogue)
    pool, geometry = candidates(args.repeat, args.joint, cat_hash)
    original, wood_path = Grid.read(Path(geometry["full_map"])), Path(cat["wood_cache"])
    if (file_hash(original.path) != geometry["map_yaml_sha256"] or file_hash(original.image_path) != geometry["map_image_sha256"] or
            any(file_hash(Path(p)) != sha for p, sha in cat["fingerprints"].items())):
        raise ValueError("A registered map or source asset has changed")
    mesh = read(wood_path)
    grid = replace(original, pixels=original.collision_projection(mesh["vertices_in_world"], mesh["triangles"], WOOD_BAND)[0])
    hull = footprint_rectangle(geometry["footprint"], geometry["padding_m"])
    requests = {s: "calibration" for s in args.calibration_site}
    if set(requests) & set(args.test_site) or len(set(args.test_site)) != len(args.test_site):
        raise ValueError("Request different calibration and test fruit")
    requests.update({s: "test" for s in args.test_site})
    reserved = {plants[s] for s in requests}
    if len(reserved) != len(requests) or reserved & immutable_trees:
        raise ValueError("Required held-out trees must be independent of the original training and calibration trees")
    rows, rejected, seen = [], [], set()
    # Round one visits each nominal park; round two uses the paired nonzero parking transform.
    for row in sorted(pool, key=lambda r: (requests.get(r["site"], "train") == "train", not r["route_clear"], -r["passes"], r["nominal_id"])):
        tree, site = row["tree"], row["site"]
        split = requests.get(site, "train")
        if tree in immutable_trees or tree in seen:
            continue
        if split == "train" and (tree in reserved or row["native_split"] != "train" or sum(r["split"] == "train" for r in rows) >= 2*args.train_trees):
            continue
        sign = -1 if tree % 2 else 1
        poses = [row["park"], shifted(row["park"], -.055, sign*.032, sign*.13)]
        allowed = [grid.covers_footprint(pose, hull) for pose in poses]
        if not allowed[0]:
            rejected.append(dict(site=site, tree=tree, nominal_id=row["nominal_id"], reason="nominal_footprint_blocked"))
            continue
        rows += [dict(id=f"{site}_{'nominal' if i == 0 else 'offset'}", split=split, index=i, parked=True, expected=site,
                      **(row | dict(park=pose, footprint_clear=allowed[i]))) for i, pose in enumerate(poses)]
        seen.add(tree)
    missing = sorted(requests.keys()-{r["site"] for r in rows})
    if missing or not any(r["split"] == "train" for r in rows):
        raise ValueError(f"Incomplete footprint-gated roster: missing reserved sites {missing}; "
                         f"trained candidates {sorted({r['site'] for r in rows if r['split'] == 'train'})}")
    rows.sort(key=lambda r: (r["index"], SPLITS.index(r["split"]), r["tree"]))
    inputs = [args.catalogue, args.repeat / "protocol.json", args.joint / "protocol.json", args.prior, args.chain, original.path,
              original.image_path, wood_path, Path(__file__), EXPERIMENT / "full_local.py", EXPERIMENT / "task_vla_rollout.py",
              EXPERIMENT / "run_full_local.sh", *[Path(r["proof"]) for r in rows]]
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = dict(schema=SCHEMA, catalogue=str(args.catalogue.resolve()), chain=str(args.chain.resolve()),
                    budget=14, rows=rows, ineligible=rejected, prior_excluded_trees=sorted(immutable_trees),
                    inputs={str(p.resolve()): file_hash(p) for p in inputs},
                    scope="Stationary, annotated expert trajectories. Nominal eligibility is not observed success or navigation.")
    save(args.output / "protocol.json", protocol)
    print(json.dumps(dict(jobs=Counter(r["split"] for r in rows), trees=sorted(seen), footprint_excluded=len(rejected))), flush=True)


def capture(args):
    root, protocol = args.output.resolve(), read(args.output / "protocol.json")
    if protocol["schema"] != SCHEMA or any(file_hash(Path(p)) != sha for p, sha in protocol["inputs"].items()):
        raise ValueError("The collection roster or declared input changed")
    catalog = read(Path(protocol["catalogue"]))
    if any(file_hash(Path(p)) != sha for p, sha in catalog["fingerprints"].items()):
        raise ValueError("The native scene, model or calibration asset changed")
    if args.adapter:
        if args.split != ["test"]:
            raise ValueError("Only the held-out test set is used for policy rollout")
        candidate = args.adapter.resolve()
        mode = "policy_"+file_hash(candidate)[:12]
    else:
        mode = "teacher"
    output = root / mode
    records = output / "records"
    records.mkdir(parents=True, exist_ok=True)
    with simulation_slot():
        todo = [r for r in protocol["rows"] if r["split"] in args.split and not (records / f"{r['id']}.json").exists()]
        for job in todo[:args.limit]:
            ident, dest = job["id"], output / job["id"]
            outcome = dict(job=job, episode=str(dest), mode=mode)
            if not job["footprint_clear"]:
                outcome.update(status="rejected", reason="reserved stationary footprint is not free")
            else:
                if shutil.disk_usage(root).free < 2*(1 << 30):
                    raise RuntimeError("Less than 2 GiB free for individual raw captures")
                control = ["--record-vla-task"] if not args.adapter else ["--vla-task-adapter", str(candidate)]
                cmd = ["bash", str(EXPERIMENT / "run_full_local.sh"), "--source", catalog["source"], "--output", str(dest),
                       "--arm-only", *control, "--paper-target", job["site"], "--park-pose", *map(str, job["park"]),
                       "--test-offset-mm", "0", "--training-wood-cache", catalog["wood_cache"], "--paper-chain-weights", protocol["chain"],
                       "--paper-chain-budget", str(protocol["budget"]), "--paper-overview-first", "--paper-ik-priority"]
                if args.video:
                    cmd.append("--record-video")
                with dest.with_suffix(".log").open("x") as log:
                    child = subprocess.run(cmd, env=dict(os.environ, APPLE_RL_ROS_DOMAIN="96", APPLE_RL_RMW="rmw_cyclonedds_cpp",
                        OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2"), stdout=log, stderr=subprocess.STDOUT, check=False)
                outcome.update(argv=cmd, exit_code=child.returncode)
                if not (dest / "mission.json").is_file():
                    outcome.update(status="infrastructure", reason="trial did not produce a simulator mission record")
                    save(records / f"{ident}.json", outcome)
                    raise RuntimeError(f"No evidence of simulator startup. Check {dest.with_suffix('.log')}")
                try:
                    if not args.adapter:
                        outcome.update(verified_episode(dest, job["site"], child.returncode))
                    else:
                        _, _, park, executed = verified_sequence(dest, job["site"], child.returncode, teacher=False)
                        outcome.update(status="accepted", actual_base_in_world=park["base_in_world"], steps=len(executed))
                except (OSError, ValueError, KeyError, RuntimeError, StopIteration) as exc:
                    outcome.update(status="rejected", reason=str(exc) or "missing ordered physical evidence")
                ledger = dest / "harvest.json"
                if ledger.is_file():
                    measured = read(ledger)["events"]
                    outcome["events"] = [r["event"] for r in measured if r["event"] in ("stem_contacts_confirmed", "stem_detached_from_tree",
                        "fruit_deposited", "arm_stowed", "vla_task_completed")]
                    outcome["ledger_sha256"] = file_hash(ledger)
                if outcome["status"] == "accepted" and not args.adapter:
                    outcome["data_sha256"] = file_hash(Path(outcome["data"]))
            save(records / f"{ident}.json", outcome)
            print(json.dumps(dict(id=ident, split=job["split"], status=outcome["status"], reason=outcome.get("reason"))), flush=True)


def summarize(args):
    plan = read(args.output / "protocol.json")
    modes = [d for d in args.output.iterdir() if d.is_dir() and (d / "records").is_dir()]
    totals = {}
    for mode in modes:
        results = {p.stem: read(p) for p in sorted((mode / "records").glob("*.json"))}
        totals[mode.name] = {s: dict(Counter(results.get(r["id"], {}).get("status", "pending")
            for r in plan["rows"] if r["split"] == s)) for s in SPLITS if mode.name == "teacher" or s == "test"}
    print(json.dumps(totals), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, fn in (("freeze", freeze), ("record", capture), ("status", summarize)):
        sub = commands.add_parser(name)
        sub.add_argument("--output", required=True, type=Path)
        sub.set_defaults(fn=fn)
        if name == "freeze":
            for field in ("catalogue", "repeat", "joint", "chain", "prior"):
                sub.add_argument("--"+field, type=Path, required=True)
            sub.add_argument("--exclude-tree", type=int, action="append", default=[])
            sub.add_argument("--calibration-site", action="append", required=True)
            sub.add_argument("--test-site", action="append", required=True)
            sub.add_argument("--train-trees", type=int, default=6, choices=range(1, 11))
        elif name == "record":
            sub.add_argument("--split", action="append", choices=SPLITS, required=True)
            sub.add_argument("--adapter", type=Path)
            sub.add_argument("--limit", type=int, choices=range(1, 41))
            sub.add_argument("--video", action="store_true")
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
