"""Register and collect a tree-disjoint contrast of real simulated closure outcomes."""

import argparse
from collections import Counter
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from .catalog import file_hash
from .collect import EXPERIMENT, simulation_slot
from .contact_protocol import CAMERA_SEC, OFFSETS_MM
from .grip_capture import candidates
from .joint_stations import WOOD_BAND, digest, footprint_rectangle, read, save
from .mobile_map import Grid
from .paired_collect import shifted


WORKER = Path(__file__).with_name("run_contact_trial.sh")
SCHEMA = "measured-orchard-contact-v1"


def freeze(args):
    catalog, prior = read(args.catalogue), read(args.prior)
    pool, geometry = candidates(args.repeat, args.joint, file_hash(args.catalogue))
    grid, mesh_path = Grid.read(Path(geometry["full_map"])), Path(catalog["wood_cache"])
    if (file_hash(grid.path) != geometry["map_yaml_sha256"] or file_hash(grid.image_path) != geometry["map_image_sha256"] or
            any(file_hash(Path(p)) != sha for p, sha in catalog["fingerprints"].items())):
        raise ValueError("A native map or orchard asset changed")
    mesh = read(mesh_path)
    nav_grid = replace(grid, pixels=grid.collision_projection(mesh["vertices_in_world"], mesh["triangles"], WOOD_BAND)[0])
    hull = footprint_rectangle(geometry["footprint"], geometry["padding_m"])
    pool = [row | dict(planned_prefix=4, coarse_hits=0) for row in pool]
    # A stowed-screened station is a candidate, not a sufficient condition to execute the arm.
    for job in geometry["jobs"]:
        evidence = args.joint/"arm_assessment/records"/(job["site"]+".json")
        if not evidence.is_file():
            continue
        assessment = read(evidence)
        if (assessment["site"], assessment["tree"]) != (job["site"], job["tree"]):
            raise ValueError("Wrong source record for the registered parking station")
        for pos, (park, screen) in enumerate(zip(job["poses"], assessment["screens"], strict=True)):
            if not screen["stowed_clear"] or not screen["ik_hits"]:
                continue
            prefix = max((sum(value == 1 for value in row["labels"])
                          for row in assessment["tested"].get(str(pos), [])), default=0)
            pool.append(dict(tree=job["tree"], site=job["site"], park=park["park"],
                             planned_prefix=prefix, coarse_hits=screen["ik_hits"], passes=0,
                             route_clear=park["route_clear"], nominal_id=f"{job['site']}_{pos}",
                             proof=str(evidence.resolve())))
    park_dx = (.075, .055, -.055)
    stations = {}
    for row in sorted(pool, key=lambda r: (-r["planned_prefix"], not r["route_clear"], -r["passes"],
                                           -r["coarse_hits"], r["nominal_id"])):
        if row["tree"] in stations or not nav_grid.covers_footprint(row["park"], hull):
            continue
        offsets = [shifted(row["park"], dx, 0., 0.) for dx in park_dx]
        legal = next((p for p in offsets if nav_grid.covers_footprint(p, hull)), None)
        if legal is not None:
            stations[row["tree"]] = row | dict(offset_park=legal)
    old_trees = {item["tree"] for key in ("old_train", "train", "calibration", "live", "source_selection", "outcomes")
                 for item in prior[key]}
    tree_for = {row["site"]: row["tree"] for row in catalog["sites"]}
    for file in prior["old_cal"]:
        with np.load(file, allow_pickle=False) as archive:
            site = archive["selected_site" if "selected_site" in archive else "selected"].item()
        if site in tree_for:
            old_trees.add(tree_for[site])
    ordered = sorted(stations.keys()-set(args.exclude_tree),
                     key=lambda t: (-stations[t]["planned_prefix"], not stations[t]["route_clear"],
                                    -stations[t]["coarse_hits"], digest(args.seed, "closure", t)))
    heldout = [t for t in ordered if t not in old_trees][:args.test_trees]
    if len(heldout) != args.test_trees:
        raise ValueError(f"Only {len(heldout)} tree-disjoint test stations have paired legal parks")
    remainder = [t for t in ordered if t not in heldout]
    if len(remainder) < args.train_trees+args.calibration_trees:
        raise ValueError("Not enough remaining training and calibration trees")
    groups = dict(train=remainder[:args.train_trees], calibration=remainder[args.train_trees:args.train_trees+args.calibration_trees],
                  test=heldout)
    rows = []
    for split, trees in groups.items():
        for index, tree in enumerate(trees):
            item = stations[tree]
            positions = ("nominal", "offset") if split == "test" else (("offset",) if index % 2 else ("nominal",))
            for variant in positions:
                rows.append(dict(id=f"{item['site']}_{variant}", split=split, tree=tree, site=item["site"],
                                 park=item["park"] if variant == "nominal" else item["offset_park"],
                                 nominal_park=item["park"], variant=variant, proof=item["proof"],
                                 prior_planned_prefix=item["planned_prefix"], prior_coarse_hits=item["coarse_hits"]))
    files = (args.catalogue, args.chain, args.prior, args.repeat/"protocol.json", args.joint/"protocol.json",
             grid.path, grid.image_path, mesh_path, Path(__file__), WORKER,
             WORKER.with_name("contact_protocol.py"), WORKER.with_name("contact_trial.py"),
             EXPERIMENT/"full_local.py", EXPERIMENT/"task_vla_rollout.py", *[Path(r["proof"]) for r in rows])
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output/"protocol.json", dict(schema=SCHEMA, catalogue=str(args.catalogue.resolve()),
         chain=str(args.chain.resolve()), old_excluded_test_trees=sorted(old_trees), groups=groups, jobs=rows, seed=args.seed,
         expected_offsets_mm=OFFSETS_MM, planned_relative_frame_sec=CAMERA_SEC,
         inputs={str(p.resolve()): file_hash(p) for p in files},
         scope="Native Gazebo close-only probes, prospective tree folds, two measured parks per test site; no motion or contact signal for a real machine"))
    print(json.dumps(dict(groups=groups, jobs=[(row["id"], row["split"], row["tree"]) for row in rows])), flush=True)


def record(args):
    output, scope = args.output.resolve(), read(args.output/"protocol.json")
    jobs = [r for r in scope["jobs"] if args.split is None or r["split"] in args.split]
    if scope["schema"] != SCHEMA or any(file_hash(Path(p)) != sha for p, sha in scope["inputs"].items()):
        raise ValueError("The freeze no longer matches registered inputs")
    catalog = read(Path(scope["catalogue"]))
    if any(file_hash(Path(p)) != sha for p, sha in catalog["fingerprints"].items()):
        raise ValueError("A registered orchard asset has changed")
    attempts = output/"attempts"
    attempts.mkdir(exist_ok=True)
    with simulation_slot():
        pending = [job for job in jobs if not (attempts/f"{job['id']}.json").exists()]
        for job in pending[:args.limit]:
            if shutil.disk_usage(output).free < 2*(1 << 30):
                raise RuntimeError("Less than 2 GiB available for original captures")
            directory = output/job["id"]
            command = ["bash", str(WORKER), "--catalogue", scope["catalogue"], "--chain", scope["chain"],
                       "--site", job["site"], "--park", *map(str, job["park"]), "--output", str(directory)]
            if args.video:
                command.append("--video")
            with directory.with_suffix(".log").open("x") as log:
                child = subprocess.run(command, env=dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2"),
                                       stdout=log, stderr=subprocess.STDOUT, check=False)
            summary = directory/"probe_summary.json"
            trials = [read(p) for p in sorted(directory.glob("probe_*/outcome.json"))]
            diagnostics = directory/"harvest.json"
            reasons = [r["error"] for r in read(diagnostics)["events"] if r["event"]=="contact_probe_failed"] if diagnostics.is_file() else []
            row = dict(job=job, argv=command, exit_code=child.returncode, reason=reasons[-1] if reasons else None,
                       trials=trials, summary=str(summary) if summary.is_file() else None,
                       outputs={str(p): file_hash(p) for p in (summary, diagnostics) if p.is_file()})
            save(attempts/f"{job['id']}.json", row)
            print(json.dumps(dict(id=job["id"], tree=job["tree"], split=job["split"], exit=row["exit_code"], reason=row["reason"],
                                  counts=dict(Counter(r["label"] for r in trials)))), flush=True)
            if not (directory/"scene/rdk/mission.json").is_file():
                raise RuntimeError(f"Research scene did not start. See {directory.with_suffix('.log')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, fn in (("freeze", freeze), ("record", record)):
        group = commands.add_parser(name)
        group.set_defaults(fn=fn)
        group.add_argument("--output", required=True, type=Path)
        if name == "freeze":
            for field in ("catalogue", "repeat", "joint", "chain", "prior"):
                group.add_argument("--"+field, type=Path, required=True)
            group.add_argument("--exclude-tree", action="append", type=int, default=[])
            group.add_argument("--seed", type=int, default=1764)
            for field, value in (("train-trees", 5), ("calibration-trees", 2), ("test-trees", 3)):
                group.add_argument("--"+field, type=int, choices=range(1, 8), default=value)
        else:
            group.add_argument("--split", action="append", choices=("train", "calibration", "test"))
            group.add_argument("--limit", type=int, choices=range(1, 101))
            group.add_argument("--video", action="store_true")
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
