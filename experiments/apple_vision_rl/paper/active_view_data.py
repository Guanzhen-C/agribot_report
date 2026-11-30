"""Register and render counterfactual views along legal forward orchard strips."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import fcntl
import json
import math
import os
from pathlib import Path

import numpy as np
import rclpy
from scipy.spatial.transform import Rotation
import yaml

from simulate import gazebo
from .active_views import MIN_MARGIN, OBSERVATION_REACH, OFFSETS, REFERENCE_OFFSET, SCHEMA, observation_features
from .body_capture import observe, render_scene
from .catalog import file_hash
from .fruit_target import LITE6_SHOULDER, RADIAL_APPLE_M, TargetDetector
from .joint_stations import WOOD_BAND, digest, displacement, footprint_rectangle, read, save
from .mobile_map import Grid
from .pair_stations import HEIGHT_RANGE, SCHEMA as PAIRS_SCHEMA, options
from .survey import Probe
from .terrain_replay import registered_mesh, support


DEVELOPMENT_TREES = {48, 116, 192}
POSE_REALIZATIONS = ((0., 0., 0.), (.015, -.020, .012))
WHEEL_RADIUS = .1275


def centers_for(sites):
    return [(np.array(item["socket_pose"][:3])+Rotation.from_euler("xyz", item["socket_pose"][3:]).apply(
             [0., 0., -RADIAL_APPLE_M])).tolist() for item in sites]


def view_pose(ground, wheels, station, perturbation):
    x, y, yaw = station
    stance = support(ground, wheels, x, y, yaw)
    roll = .5*(stance["front_crossfall_rad"]+stance["rear_crossfall_rad"])
    dr, dp, dz = perturbation
    return [x, y, float(np.mean(stance["wheel_ground_m"]))+WHEEL_RADIUS+dz,
            *Rotation.from_euler("xyz", [roll+dr, -stance["rise_rad"]+dp, yaw]).as_quat().tolist()]


def freeze(args):
    prior = read(args.pairs)
    catalog_file = Path(prior["catalog"])
    catalog = read(catalog_file)
    grid = Grid.read(Path(prior["map"]))
    source = Path(catalog["source"])
    if (prior["schema"] != PAIRS_SCHEMA or file_hash(catalog_file) != prior["catalog_sha256"] or
            [file_hash(grid.path), file_hash(grid.image_path)] != prior["map_sha"]):
        raise ValueError("The map and catalogue must match the original paired registration")
    installed = grid.verify_parent(Grid.read(source / "rdk/map.yaml"))
    inputs = {args.pairs: file_hash(args.pairs), catalog_file: prior["catalog_sha256"],
              grid.path: prior["map_sha"][0], grid.image_path: prior["map_sha"][1],
              Path(prior["detector"])/"fit.json": prior["detector_fit_sha256"],
              Path(prior["adapter"]): prior["adapter_sha256"]}
    inputs.update({Path(p): sha for p, sha in catalog["fingerprints"].items()})
    ground_file, ground, wheels = registered_mesh(source / "world.sdf", source / "vehicle.sdf")
    for path in (ground_file, source / "vehicle.sdf", source / "vehicle.urdf", Path(catalog["wood_cache"]),
                 Path(__file__), Path(__file__).with_name("active_views.py")):
        inputs[path] = file_hash(path)
    if any(file_hash(p) != sha for p, sha in inputs.items()):
        raise ValueError("A registered simulation asset changed")
    mesh = read(Path(catalog["wood_cache"]))
    overlay, _ = grid.collision_projection(mesh["vertices_in_world"], mesh["triangles"], WOOD_BAND)
    grid = replace(grid, pixels=overlay)
    nav = yaml.safe_load((source / "rdk/nav2.yaml").read_text())
    hull = json.loads(nav["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    strip = footprint_rectangle(hull, .035, egress=OFFSETS[-1])
    inventory, trees = {item["site"]: item for item in catalog["sites"]}, defaultdict(list)
    for item in catalog["sites"]:
        if HEIGHT_RANGE[0] <= item["socket_pose"][2] <= HEIGHT_RANGE[1]:
            trees[item["tree"]].append(item)
    trees = {tree: items for tree, items in trees.items() if len(items) >= 2}
    all_folds = defaultdict(set)
    for item in catalog["sites"]:
        all_folds[item["tree"]].add(item["split"])
    strict = {job["tree"]: job["proposals"] for job in prior["jobs"] if job["stratum"] == "new_to_both_models"}
    disallowed_test = set(prior["detector_seen_trees"]) | set(prior["excluded_trees"]) | DEVELOPMENT_TREES
    test_pool = sorted(set(trees)&set(strict)-disallowed_test, key=lambda t: digest(args.seed, "strict", t))
    test_pool += sorted((t for t in trees if t not in strict and t not in disallowed_test and
                        all_folds[t] == {"test_unseen_tree"}), key=lambda t: digest(args.seed, "extend", t))
    previous = {job["tree"]: job["proposals"] for job in prior["jobs"]}
    cases, rejections = [], []

    def select(pool, fold, cap, stratum=None):
        count = 0
        for tree in pool:
            references = previous.get(tree)
            if not references and tree not in strict:
                references = options(trees[tree], grid, hull, 3)[0]
            for reference in references or ():
                beginning = displacement(reference["park"], -REFERENCE_OFFSET)
                if not reference["route_clear"] or not grid.covers_footprint(beginning, strip):
                    continue
                points = [displacement(beginning, distance) for distance in OFFSETS]
                replicas = POSE_REALIZATIONS[:1] if fold == "train" else POSE_REALIZATIONS
                try:
                    bases = [[view_pose(ground, wheels, point, perturbation) for point in points] for perturbation in replicas]
                except ValueError:
                    continue
                items = [inventory[site] for site in reference["sites"]]
                cases.append(dict(tree=tree, fold=fold, stratum=stratum, sites=reference["sites"], expected_centers=centers_for(items),
                                  observation_origin=beginning, route_start=reference["start"], cargo_exit=reference["exit"],
                                  bases=bases, positions=points, source="v10 geometry" if tree in previous else "catalogue geometry"))
                count += 1
                break
            else:
                rejections.append(dict(tree=tree, fold=fold, status="no_checked_forward_strip"))
            if count >= cap:
                break
        return count

    strict_count = select(test_pool, "holdout", args.holdout, "full_stack_unseen")
    if strict_count < args.holdout:
        broader = sorted(set(trees)-set(test_pool)-set(strict)-DEVELOPMENT_TREES,
                         key=lambda tree: (all_folds[tree] == {"validation"},
                                           digest(args.seed, "policy-holdout", tree)))
        select(broader, "holdout", args.holdout-strict_count, "view_policy_unseen")
    excluded = set(strict) | {c["tree"] for c in cases} | DEVELOPMENT_TREES
    for role, size in (("train", args.train), ("validation", args.validation)):
        pool = sorted((tree for tree in trees if tree not in excluded and all_folds[tree] == {role}),
                      key=lambda tree: digest(args.seed, role, tree))
        select(pool, role, size)
    counts = dict(Counter(case["fold"] for case in cases))
    if min(counts.get(fold, 0) for fold in ("train", "validation", "holdout")) < 4:
        raise ValueError(f"Too few geometry-qualified trees: {counts}")
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", dict(schema=SCHEMA, catalogue=str(catalog_file), detector=prior["detector"],
         detector_fit_sha256=prior["detector_fit_sha256"], adapter=prior["adapter"], map=str(grid.path), installed_map_crop=installed,
         inputs={str(p.resolve()): sha for p, sha in inputs.items()}, offsets=OFFSETS, seed=args.seed,
         counts=counts, cases=cases, geometry_rejections=rejections,
         scope="Fixed rendered body camera sequence with terrain-conditioned poses, not Gazebo navigation or arm motion"))
    print(json.dumps(dict(cases=counts, full_stack_unseen=strict_count, no_strip=len(rejections),
                          planned_frames=sum(len(c["bases"])*len(OFFSETS) for c in cases))), flush=True)


def capture(args):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("95", "1"):
        raise RuntimeError("Use the isolated local survey launcher")
    spec = read(args.protocol)
    if spec["schema"] != SCHEMA or list(OFFSETS) != spec["offsets"] or any(file_hash(Path(p)) != sha for p, sha in spec["inputs"].items()):
        raise ValueError("A frozen candidate or simulator source changed")
    catalog = read(Path(spec["catalogue"]))
    inventory = {item["site"]: item for item in catalog["sites"]}
    detector = TargetDetector(Path(spec["detector"]), "rgbd_counterfactual", spec["detector_fit_sha256"])
    root = args.output.resolve()
    with (Path("/tmp") / f"orchard-rgbd-{os.getuid()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root.mkdir(parents=True, exist_ok=False)
        frames = root / "frames"
        frames.mkdir()
        render_scene(Path(catalog["source"]), root / "world.sdf", True)
        records = []
        rclpy.init()
        probe = Probe()
        try:
            with gazebo(root, root / "gazebo.log") as (process, _), (root / "captures.jsonl").open("x", buffering=1) as log:
                probe.wait_for_simulator()
                for case in spec["cases"]:
                    for replica, bases in enumerate(case["bases"]):
                        for index, base in enumerate(bases):
                            key = f"{case['tree']}_{replica}_{index}"
                            record = dict(id=key, tree=case["tree"], replica=replica, index=index)
                            if process.poll() is not None:
                                raise RuntimeError("Scene process stopped during registered camera capture")
                            try:
                                frame, _ = observe(probe, {"base": base}, inventory[case["sites"][0]])
                                candidates, probability = detector.predict(frame["rgb"], frame["depth_m"], frame["camera_in_base"],
                                    frame["fov"], LITE6_SHOULDER, margin=MIN_MARGIN, far_shoulder=OBSERVATION_REACH)
                            except (TimeoutError, RuntimeError) as error:
                                record["error"] = str(error)
                            else:
                                feature = observation_features(frame["depth_m"], probability, candidates)
                                filename = frames / (key+".npz")
                                np.savez_compressed(filename, **frame, features=feature, probability=probability)
                                record.update(base=frame["measured_base"], candidates=candidates,
                                              path=str(filename.relative_to(root)), sha256=file_hash(filename))
                            records.append(record)
                            log.write(json.dumps(record, allow_nan=False)+"\n")
                    if len(records) % 50 == 0:
                        print(json.dumps(dict(total=len(records), successful=sum("path" in r for r in records))), flush=True)
        finally:
            probe.destroy_node()
            rclpy.try_shutdown()
        save(root / "summary.json", dict(protocol=str(args.protocol.resolve()), protocol_sha256=file_hash(args.protocol),
             detector=detector.provenance, records=records, captured=sum("path" in r for r in records), expected=len(records)))
        print(json.dumps(dict(captured=sum("path" in r for r in records), expected=len(records))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    registration = modes.add_parser("freeze")
    registration.add_argument("--pairs", type=Path, required=True)
    registration.add_argument("--seed", type=int, default=81120)
    registration.add_argument("--train", type=int, default=64)
    registration.add_argument("--validation", type=int, default=16)
    registration.add_argument("--holdout", type=int, default=24)
    registration.set_defaults(action=freeze)
    data = modes.add_parser("capture")
    data.add_argument("--protocol", type=Path, required=True)
    data.set_defaults(action=capture)
    for command in (registration, data):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "freeze" and min(args.train, args.validation, args.holdout) < 4:
        parser.error("Each split needs at least four trees")
    args.action(args)


if __name__ == "__main__":
    main()
