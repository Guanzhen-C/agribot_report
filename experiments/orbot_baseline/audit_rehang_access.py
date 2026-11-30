"""Screen physical chassis clearance and local ingress/egress for an orchard station."""

import argparse
from dataclasses import replace
from itertools import product
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from agribot_hil_apple.manual_orchard_scene import (
    OrchardBranches, WOOD_OBSTACLE_BAND_M, add_wood_to_map, drive_geometry, swept_footprint,
)
from agribot_vehicle_config_tools.model import footprint
from experiments.apple_vision_rl.paper.joint_routes import leg
from experiments.apple_vision_rl.paper.joint_stations import footprint_rectangle
from experiments.apple_vision_rl.paper.mobile_map import Grid


EXTRA_CLEARANCE_M = .10


def wood_grid(grid, branches, anchor, span=4.):
    xy = np.asarray(anchor[:2])
    pixels = add_wood_to_map(grid.pixels, grid.pixel, 255 if grid.config["negate"] else 0,
                             branches, (xy - span, xy + span))
    return replace(grid, pixels=pixels)


def free_padding(grid, hull, park):
    return max((p for p in (0., .025, .05, .075, .1, .125, .15, .2, .25)
                if grid.covers_footprint(park, footprint_rectangle(hull, p))), default=None)


def reverse_ingress(leg):
    return leg | {"direction": "reverse", "path": leg["path"][::-1],
                  "curvature_m_inv": -leg["curvature_m_inv"]}


def assess(grid, hull, park, radius):
    margin = free_padding(grid, hull, park)
    status = dict(pose=park, extra_clearance_m=margin, approach=None, exit=None)
    if margin is None or margin < EXTRA_CLEARANCE_M:
        return status
    padded = footprint_rectangle(hull, EXTRA_CLEARANCE_M)
    inbound = leg(grid, padded, park, radius, -1)["selected"]
    if inbound is None:
        return status
    outbound = leg(grid, padded, park, radius, 1)["selected"]
    status["approach"] = inbound
    # Reversing the certified ingress retraces the same footprint; a different
    # controller still needs to validate it against live obstacles before moving.
    status["exit"] = dict(direction="forward", **outbound) if outbound is not None else reverse_ingress(inbound)
    return status


def alternatives(center, grid, hull, radius):
    poses = []
    for dx, dy, degrees in product(np.arange(.38, .83, .055), np.arange(-.47, .48, .055), range(-180, 180, 10)):
        if math.dist((dx, dy, center[2] - .07), (.252, 0., .384)) > .57:
            continue
        yaw = math.radians(degrees)
        c, s = math.cos(yaw), math.sin(yaw)
        x, y = center[0] - c * dx + s * dy, center[1] - s * dx - c * dy
        # Favor an along-row heading and a view in front of one chassis camera.
        goodness = .20 * abs(s) + .35 * abs(dx - .64) + .20 * abs(abs(dy) - .22)
        if y >= center[1] and grid.covers_footprint((x, y, yaw), footprint_rectangle(hull, EXTRA_CLEARANCE_M)):
            poses.append((goodness, [float(x), float(y), yaw]))
    k = 0
    chosen = []
    for _, pose in sorted(poses):
        if any(math.dist(pose[:2], old["pose"][:2]) < .075 and
               abs(math.remainder(pose[2] - old["pose"][2], math.tau)) < .3 for old in chosen):
            continue
        k += 1
        row = assess(grid, hull, pose, radius)
        if row["approach"] is not None and row["approach"]["adjacent_curvatures_clear"]:
            chosen.append(row)
        if len(chosen) == 6 or k >= 45:
            break
    return chosen


def run(args):
    config = json.loads(args.vehicle.read_text())
    model = ET.parse(args.vehicle.parent / "models/ackermann_current.sdf").find("model")
    _, radius, steering = drive_geometry(model)
    hull = swept_footprint(footprint(config | {"implements": []}), config["geometry"], steering)
    manifest = json.loads(args.rehang.read_text())
    site = f"background_{args.site}"
    fruit = next((row for row in manifest["moves"] if row["site"] == site), None)
    if fruit is not None:
        center = [*fruit["branch"][:2], fruit["branch"][2] - .072]
        parks = fruit["screened_parking"]
    elif args.catalog is not None:
        source = json.loads(args.catalog.read_text())
        row, = [row for row in source["rows"] if row["site"] == site]
        x, y, z = row["socket_pose"][:3]
        center, parks = [x, y, z - .032], []
    else:
        raise ValueError("An original unmodified fruit requires the inventory catalog")
    base_map = Grid.read(args.map)
    grid = wood_grid(base_map, OrchardBranches(args.world), center)
    existing = [assess(grid, hull, park, radius) | {"map_only_extra_clearance_m": free_padding(base_map, hull, park)}
                for park in parks]
    candidates = alternatives(center, grid, hull, radius)
    doc = dict(site=args.site, check="static route and chassis clearance, not physical driving",
               body_band_m=WOOD_OBSTACLE_BAND_M, clearance_required_m=EXTRA_CLEARANCE_M,
               turn_radius_m=radius, footprint=hull, map=str(args.map.resolve()),
               local_grid_center=center, existing=existing, candidates=candidates)
    with args.output.open("x") as stream:
        json.dump(doc, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({
        "existing": [{k: r[k] for k in ("pose", "extra_clearance_m", "map_only_extra_clearance_m")} for r in existing],
        "candidates": [{"pose": row["pose"], "exit": row["exit"]["direction"],
                        "extra_clearance_m": row["extra_clearance_m"]} for row in candidates]
    }), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("vehicle", "rehang", "map", "world", "output"):
        p.add_argument(f"--{field}", required=True, type=Path)
    p.add_argument("--site", type=int, required=True)
    p.add_argument("--catalog", type=Path)
    run(p.parse_args())
