"""Admit alternate original parking poses only when all ingress and departure witnesses pass."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
from itertools import product
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import yaml

from . import full_orchard_departure_frontier as route_checks
from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import check_rejoin, ordered_passages, read_trace
from .full_orchard_tool_parks import GROUND
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid
from .orchard_smac_preflight import DOMAIN, planner


SITES = {"background_180", "background_307", "background_905", "background_953"}


def key(pose):
    return tuple(round(value, 3) for value in pose)


def new_guides(original, prior_pose, tried, pose, span, trace, fields, footprint):
    seen = {key(x) for x in tried} if key(pose) == key(prior_pose) else set()
    # Introduce slight heading offsets in addition to the recorded straight-lane guides.
    short = [route_checks.shifted(pose, offset) for offset in product(
        (1.44, 1.62, 1.97, 2.30, 2.87, 3.25), (.17, -.17, .28, -.28, 0., .43, -.43), (-.13, .13, -.07, .07))]
    short.sort(key=lambda position: math.dist(pose[:2], position[:2]) +
               abs(math.remainder(pose[2] - position[2], math.tau))*1.1)
    for goal in [*original(pose, span, trace, fields, footprint), *short]:
        sig = key(goal)
        if sig in seen or math.dist(pose[:2], goal[:2]) > span:
            continue
        seen.add(sig)
        try:
            check_rejoin(pose, goal, fields[0], footprint)
        except ValueError:
            continue
        if fields[1].covers_footprint(goal, footprint):
            yield goal


def run(a):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (DOMAIN, "1"):
        raise RuntimeError("Use the isolated native planner, not the running collector")
    fixed, inventory, planning = (a.campaign/name for name in ("fixed_route.json", "route_fruit_inventory.json",
                                                              "nav2_planning.yaml"))
    route, stock, geometry, prior_routes = map(read, (fixed, inventory, a.geometry, a.prior_routes))
    arm, measured = read(a.arm), read(a.drift)
    iso_trace, done = a.reference/"nav_truth.jsonl", a.reference/"verified_collection.json"
    trace, terminal = read_trace(iso_trace), read(done)
    if (geometry["schema"] != GROUND or geometry["bias"]["perturbation"] != 0 or
            not terminal["full_route"] or len(ordered_passages(trace, route["waypoints"])) != 23 or
            [k["pose"] for k in stock["anchors"]] != route["waypoints"]):
        raise ValueError("Use unchanged original parks and a completed stock route witness")
    drift = measured["drift_samples"]
    if not drift or any(len(v) != 3 or not all(map(math.isfinite, v)) for v in drift):
        raise ValueError("Expected a measured post-pick departure envelope")
    original = {r["site"]: r["tree"] for r in stock["rows"]}
    previous = {r["site"]: r["park"] for r in arm["results"] if r["site"] in SITES and any(
        c["passed"] for c in r["checks"])}
    blocked = {r["site"]: r["tests"] for r in prior_routes["results"] if r["site"] in SITES and not r["passed"]}
    candidates = [r for r in geometry["rows"] if r["site"] in SITES]
    if set(previous) != SITES or set(blocked) != SITES or {r["site"] for r in candidates} != SITES:
        raise ValueError("This recovery only addresses the four witnessed arm-positive route failures")
    nav = Path(route["source"])/"rdk/nav2.yaml"
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    grid = Grid.read(Path(route["map"]))
    wood = read(a.wood)
    projected, *_ = grid.collision_projection(wood["vertices_in_world"], wood["triangles"], WOOD_BAND)
    fields = grid, replace(grid, pixels=projected)
    pins = geometry["inputs"] | prior_routes["inputs"] | arm["inputs"] | measured["inputs"] | terminal["inputs"]
    pins |= fingerprints([Path(__file__), fixed, inventory, planning, a.geometry, a.arm, a.prior_routes,
                          a.drift, a.wood, iso_trace, done, nav, grid.path, grid.image_path])
    require_hashes(pins)
    out = a.output
    out.mkdir(parents=True, exist_ok=False)
    summary, ready, routes = [], [], []
    generator = route_checks.guide_candidates
    with contextmanager(planner)(grid, planning, route["pose"], out) as query:
        for row in candidates:
            site = row["site"]
            if original[site] != row["tree"]:
                raise ValueError("Original fruit tree assignment changed")
            fitting = []
            old_guides = [d["guide"] for d in blocked[site].get("departure", []) if d["guide"] is not None]
            for park in row["atlas_parks"]:
                states = route_checks.departure_starts(park, park["models"][:3], drift)
                obstacles = [dict(pose=s, stock=not grid.covers_footprint(s, footprint),
                                  low_wood=not fields[1].covers_footprint(s, footprint)) for s in states]
                obstructions = [r for r in obstacles if r["stock"] or r["low_wood"]]
                if obstructions:
                    summary.append(dict(site=site, park=park["pose"], accepted=False,
                                        reason="unsafe_departure_start", blocked_starts=obstructions))
                    continue

                def search(pose, span, reference, local_fields, body):
                    return new_guides(generator, previous[site]["pose"], old_guides, pose, span, reference, local_fields, body)

                option = dict(site=site, tree=row["tree"], park=park, bases=park["models"][:3], hints=[], depth=None)
                with patch.object(route_checks, "guide_candidates", search):
                    result, report = route_checks.prequalify(query, route, stock["anchors"], option, trace,
                                                              fields, footprint, a.guides, drift)
                summary.append(dict(site=site, park=park["pose"], accepted=result is not None, **report))
                if result:
                    routes.append(result)
                    fitting.append(park)
            if fitting:
                ready.append(row | dict(atlas_parks=fitting))
            print(json.dumps(dict(site=site, route_qualified=len(fitting))), flush=True)
    require_hashes(pins)
    check_file = out/"route_checks.json"
    save(check_file, dict(inputs=pins, results=summary, accepted=routes, stock_waypoints=23))
    augmented = pins | fingerprints([check_file])
    save(out/"arm_candidates.json", dict(schema=GROUND, inputs=augmented, bias=geometry["bias"], rows=ready,
         scope="Only route-safe original candidates. Arm, contact, and tray retention not yet established here."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "geometry", "arm", "prior-routes", "reference", "drift", "wood", "output"):
        p.add_argument("--" + name, type=lambda v: Path(v).resolve(), required=True)
    p.add_argument("--guides", type=int, choices=range(1, 31), default=21)
    run(p.parse_args())
