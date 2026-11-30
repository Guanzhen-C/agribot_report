"""Qualify a short departure from a fruit park back onto a measured original lane."""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path

from scipy.spatial.transform import Rotation
import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import (REJOIN_FORWARD_M, UNLOAD_MODE, check_rejoin, load_plan,
                                  ordered_passages, read_trace, rejoin_displacement)
from .full_orchard_pass_queue import path_check
from .joint_stations import read, save
from .mobile_map import Grid, blocked_segment
from .orchard_smac_preflight import DOMAIN, planner


def measured_rejoins(park, trace, grid, footprint, span, limit=12):
    candidates = []
    for row in trace:
        if not row["permitted"]:
            continue
        p = row["pose"]
        if math.dist(p[:2], park[:2]) > min(span, 3.7):
            continue
        yaw = float(Rotation.from_quat(p[3:]).as_euler("xyz")[2])
        pose = [*p[:2], yaw]
        try:
            check_rejoin(park, pose, grid, footprint)
        except ValueError:
            continue
        forward, side, turn = rejoin_displacement(park, pose)
        candidates.append(dict(pose=pose, sim_time_sec=row["sim_time_sec"], forward_m=forward, side_m=side,
                               ranking=abs(forward-(REJOIN_FORWARD_M[1]-.30))+.9*turn))
    selected = []
    for candidate in sorted(candidates, key=lambda r: r["ranking"]):
        if all(math.dist(candidate["pose"][:2], old["pose"][:2]) >= .14 for old in selected):
            selected.append(candidate)
        if len(selected) == limit:
            break
    return selected


def start_clear(path, guide, grid, footprint):
    if len(path) < 2:
        return dict(accepted=False, reason="No departure segment")
    end = min(range(len(path)), key=lambda i: math.dist(path[i][:2], guide[:2]))
    part = path[:end+1]
    gap = math.dist(part[-1][:2], guide[:2])
    yaw = abs(math.remainder(part[-1][2]-guide[2], math.tau))
    extent = sum(math.dist(a[:2], b[:2]) for a, b in zip(part, part[1:]))
    blocked = blocked_segment(grid, part, footprint)
    return dict(accepted=gap <= .15 and yaw <= .20 and len(part) >= 3 and extent <= 4.3 and blocked is None,
                guide_gap_m=gap, guide_yaw_rad=yaw, swept_m=extent, first_blocked_pose=blocked)


def run(campaign, source, reference, out, sites):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (DOMAIN, "1"):
        raise RuntimeError("Use the private planning-only ROS domain")
    unload = read(source).get("unload_mode") == UNLOAD_MODE
    spec, enrolled = load_plan(source, unload)
    if not sites or len(set(sites)) != len(sites) or set(sites)-set(enrolled):
        raise ValueError("Request distinct original parked fruit from the existing plan")
    evidence, truth = reference/"verified_collection.json", reference/"nav_truth.jsonl"
    check, rows = read(evidence), read_trace(truth)
    require_hashes(check["inputs"])
    if not check["full_route"] or len(ordered_passages(rows, spec["fixed_waypoints"])) != 23:
        raise ValueError("A lane witness must come from a physically completed original 23-point route")

    inventory = campaign/"route_fruit_inventory.json"
    original = read(inventory)
    require_hashes(original["inputs"])
    if [r["pose"] for r in original["anchors"]] != spec["fixed_waypoints"]:
        raise ValueError("Station order differs from the unchanged orchard route")
    arc = {r["waypoint"]: r["arc_m"] for r in original["anchors"]}
    config, nav = campaign/"nav2_planning.yaml", Path(spec["source"])/"rdk/nav2.yaml"
    grid = Grid.read(Path(spec["full_map"]))
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    inputs = spec["inputs"] | original["inputs"] | check["inputs"] | fingerprints(
        [source, inventory, evidence, truth, config, nav, grid.path, grid.image_path, Path(__file__)])
    require_hashes(inputs)
    out.mkdir(parents=True, exist_ok=False)
    legs, attempts, start = [dict(leg) for leg in spec["legs"]], [], spec["start"]
    with contextmanager(planner)(grid, config, start, out) as query:
        for i, leg in enumerate(legs):
            park = legs[i-1]["harvest"] if i else None
            if park and set(park["sites"]) & set(sites):
                if "rejoin" in park:
                    raise ValueError("A selected departure already has a rejoin")
                upcoming = [arc[leg["passes"][0]]] if leg["passes"] else []
                if leg["harvest"]:
                    upcoming.append(leg["harvest"]["arc_m"])
                span = min(upcoming)-park["arc_m"]-.15
                offers = measured_rejoins(park["pose"], rows, grid, footprint, span)
            else:
                offers = [None]
            leg_tests, admitted = [], None
            for offer in offers:
                goals = [offer["pose"], *leg["goals"]] if offer else leg["goals"]
                path, status, elapsed = query(start, goals)
                match = path_check(path, status, goals)
                departure = start_clear(path, offer["pose"], grid, footprint) if offer and match["accepted"] else None
                receipt = dict(guide=offer, goals=goals, path=path, native_status=status, planning_wall_s=elapsed,
                               native=match, rejoin=departure)
                leg_tests.append(receipt)
                if match["accepted"] and (not offer or departure["accepted"]):
                    admitted = receipt
                    break
            attempts.append(dict(start=start, trials=leg_tests, accepted=admitted is not None))
            if admitted is None:
                break
            if admitted["guide"]:
                legs[i-1]["harvest"] = park | dict(rejoin=admitted["guide"]["pose"])
                leg["goals"] = admitted["goals"]
            start = leg["goals"][-1]

    count = sum(row["accepted"] for row in attempts)
    selected = {s for r in legs if r["harvest"] and "rejoin" in r["harvest"] for s in r["harvest"]["sites"]}
    admitted = count == len(legs) and set(sites) <= selected
    proof = out/"rejoin_preflight.json"
    save(proof, dict(inputs=inputs, admitted=admitted, requested=sites, legs=attempts,
         scope="Measured safe-lane reference with native static Smac planning only. No execution or harvest verdict."))
    if admitted:
        result = out/"capture_pass.json"
        save(result, spec | dict(legs=legs, inputs=inputs | fingerprints([proof])))
        load_plan(result, unload)
    print(json.dumps(dict(admitted=admitted, checked_legs=count, total_legs=len(legs), guide_sites=sorted(selected))),
          flush=True)
    return admitted


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "source", "reference", "output"):
        p.add_argument("--"+name, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--site", action="append", required=True)
    args = p.parse_args()
    raise SystemExit(0 if run(args.campaign, args.source, args.reference, args.output, args.site) else 1)
