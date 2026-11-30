"""Freeze forward orchard stations before any arm checks or driving outcomes."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .catalog import file_hash, near_pose, projection
from .mobile_map import Grid


SCHEMA = "forward-vehicle-arm-station-v1"
BASE_Z = .045
WOOD_BAND = (-.12, .36)
HEIGHT_BAND = (.50, .82)
LEG_M = 1.65
PADDING = .045
YAW_DEG = (0, 5, -5, 10, -10, 15, -15, 180, 175, -175, 170, -170, 165, -165)
OFFSETS_X = (.33, .41, .49, .57)
OFFSETS_Y = (.19, .26, .33, .40)


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def digest(seed, *parts):
    return sha256(":".join(map(str, (seed, *parts))).encode()).hexdigest()


def sampled_fruits(sites, excluded, count, seed):
    by_tree = defaultdict(list)
    for item in sites:
        if item["tree"] not in excluded and HEIGHT_BAND[0] <= item["socket_pose"][2] <= HEIGHT_BAND[1]:
            by_tree[item["tree"]].append(item)
    chosen = sorted(by_tree, key=lambda tree: digest(seed, "tree", tree))[:count]
    return [min(by_tree[t], key=lambda site: digest(seed, "fruit", site["site"])) for t in chosen], len(by_tree)


def footprint_rectangle(footprint, pad=0., ingress=0., egress=0.):
    x, y = np.asarray(footprint).T
    left, right = float(x.min())-pad-ingress, float(x.max())+pad+egress
    bottom, top = float(y.min())-pad, float(y.max())+pad
    return [[left, bottom], [right, bottom], [right, top], [left, top]]


def displacement(pose, distance):
    x, y, yaw = pose
    return [x+distance*math.cos(yaw), y+distance*math.sin(yaw), yaw]


def snap(pose, grid):
    x, y, yaw = pose
    ox, oy, _ = grid.config["origin"]
    cell = grid.config["resolution"]
    return [ox+(math.floor((x-ox)/cell)+.5)*cell, oy+(math.floor((y-oy)/cell)+.5)*cell,
            math.remainder(yaw, math.tau)]


def ranked_stops(item, grid, footprint):
    tx, ty, *_ = item["socket_pose"]
    parked, swept = footprint_rectangle(footprint, PADDING), footprint_rectangle(footprint, PADDING, LEG_M, LEG_M)
    raw = [(candidate["park"], "catalogue") for candidate in item["candidates"]]
    for heading in YAW_DEG:
        yaw = math.radians(heading)
        c, s = math.cos(yaw), math.sin(yaw)
        for x in OFFSETS_X:
            for lateral in OFFSETS_Y:
                for y in (lateral, -lateral):
                    raw.append(([tx-c*x+s*y, ty-s*x-c*y, yaw], "aisle"))
    accepted, seen = [], set()
    for initial, origin in raw:
        pose = snap(initial, grid)
        key = tuple(round(value, 6) for value in pose)
        if key in seen:
            continue
        seen.add(key)
        if not grid.covers_footprint(pose, parked):
            continue
        x, y, yaw = pose
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = c*(tx-x)+s*(ty-y), -s*(tx-x)+c*(ty-y)
        uv = projection(item, pose, BASE_Z)
        workspace = abs(dx-.42)+abs(abs(dy)-.29)
        visibility_penalty = .12 if uv is None else abs(uv[0]-320)/2700
        priority = workspace+visibility_penalty+.05*abs(math.sin(yaw))
        through = grid.covers_footprint(pose, swept)
        accepted.append(dict(park=pose, start=displacement(pose, -LEG_M), exit=displacement(pose, LEG_M),
                             base=[x, y, BASE_Z, *Rotation.from_euler("z", yaw).as_quat().tolist()],
                             source=origin, priority=priority, route_clear=through, projected_uv=uv))
    accepted.sort(key=lambda row: (row["priority"], row["park"]))
    return accepted, len(seen)


def sparse_frontier(rows, count):
    selected = []
    for i, row in enumerate(rows):
        if any(near_pose(row["park"], rows[j]["park"]) for j in selected):
            continue
        selected.append(i)
        if len(selected) == count:
            break
    return selected


def station_record(item, accepted, hypotheses, probe_poses):
    plain = sparse_frontier(accepted, probe_poses)
    allowed = [i for i, row in enumerate(accepted) if row["route_clear"]]
    route = [allowed[i] for i in sparse_frontier([accepted[j] for j in allowed], probe_poses)]
    indexes = sorted(set(plain+route))
    ids = {j: i for i, j in enumerate(indexes)}
    return dict(site=item["site"], tree=item["tree"], catalog_split=item["split"], socket_pose=item["socket_pose"],
                registered_hypotheses=hypotheses, sampled_stationary_free=len(accepted), sampled_forward_free=len(allowed),
                poses=[accepted[i] for i in indexes], probes=dict(arm_only=[ids[i] for i in plain],
                                                                joint=[ids[i] for i in route]))


def run(args):
    path = args.catalog.resolve()
    catalogue = read(path)
    sha = file_hash(path)
    for source, expected in catalogue["fingerprints"].items():
        if file_hash(Path(source)) != expected:
            raise ValueError(f"Pinned orchard input has changed: {source}")
    records = {}
    excluded = set(args.exclude_tree)
    for file in args.exclude:
        val = read(file)
        if val["catalog_sha256"] != sha:
            raise ValueError("Excluded cohort is not from this orchard inventory")
        excluded.update(job["tree"] for job in val["jobs"])
        records[str(file.resolve())] = file_hash(file)
    fruit, population = sampled_fruits(catalogue["sites"], excluded, args.count, args.seed)
    if len(fruit) < args.count:
        raise ValueError("Fewer eligible unused trees than the declared prospective roster")
    source = Path(catalogue["source"])
    original = Grid.read(args.full_map)
    installed = Grid.read(source / "rdk/map.yaml")
    installed_crop = original.verify_parent(installed)
    wood = read(Path(catalogue["wood_cache"]))
    trunk_sha = wood["source_sha256"]
    # The catalogue pins the source mesh cache and world; chain collection rechecks their linkage.
    pixels, projected = original.collision_projection(wood["vertices_in_world"], wood["triangles"], WOOD_BAND)
    grid = replace(original, pixels=pixels)
    nav = yaml.safe_load((source / "rdk/nav2.yaml").read_text())
    footprint = json.loads(nav["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    args.output.mkdir(parents=True, exist_ok=False)
    frozen = dict(schema=SCHEMA, catalog=str(path), catalog_sha256=sha, known_tree_sources=records,
                  excluded_trees=sorted(excluded), seed=args.seed, eligible_unused_trees=population,
                  height_band=HEIGHT_BAND, fixed_base_z=BASE_Z, leg_m=LEG_M, padding_m=PADDING,
                  heading_bins_deg=YAW_DEG, workspace_offsets=[OFFSETS_X, OFFSETS_Y], max_cheap_per_method=args.probe_poses,
                  footprint=footprint, full_map=str(original.path), map_yaml_sha256=file_hash(original.path),
                  map_image_sha256=file_hash(original.image_path), installed_pixel_crop=installed_crop,
                  native_trunk_sha256=trunk_sha, wood_projection=projected,
                  frozen_roster=[dict(site=item["site"], tree=item["tree"]) for item in fruit])
    # No arm prompt, label, or measured drive can affect the choices above.
    save(args.output / "roster.json", frozen)
    jobs = []
    for item in fruit:
        accepted, count = ranked_stops(item, grid, footprint)
        jobs.append(station_record(item, accepted, count, args.probe_poses))
    save(args.output / "protocol.json", frozen | dict(jobs=jobs))
    counts = Counter("forward_candidate" if row["probes"]["joint"] else
                     "stationary_only" if row["probes"]["arm_only"] else "no_clear_stop" for row in jobs)
    summary = dict(trees=len(jobs), sampled_hypotheses=sum(row["registered_hypotheses"] for row in jobs), outcomes=dict(counts))
    save(args.output / "geometry.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "full-map", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--exclude", action="append", type=Path, default=[])
    parser.add_argument("--exclude-tree", action="append", type=int, default=[])
    parser.add_argument("--count", default=36, type=int)
    parser.add_argument("--seed", default=81120, type=int)
    parser.add_argument("--probe-poses", default=5, type=int)
    args = parser.parse_args()
    if not 1 <= args.probe_poses <= 8 or not 1 <= args.count <= 120 or args.seed < 0:
        parser.error("Invalid cohort budget")
    run(args)


if __name__ == "__main__":
    main()
