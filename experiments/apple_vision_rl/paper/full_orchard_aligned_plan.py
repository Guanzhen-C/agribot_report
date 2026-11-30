"""Add a checked straight lead-in to selected original-route parking goals."""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path

import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import UNLOAD_MODE, check_lead_in, load_plan
from .full_orchard_pass_queue import path_check
from .joint_stations import read, save
from .mobile_map import Grid, blocked_segment
from .orchard_smac_preflight import DOMAIN, planner


def add_lead_in(leg, distance, grid, footprint):
    park = leg["harvest"]
    x, y, yaw = park["pose"]
    if ("lead_in" in park or not math.isfinite(distance) or distance <= 0. or
            len(leg["goals"]) != len(leg["passes"])+1 or leg["goals"][-1] != park["pose"]):
        raise ValueError("Only a previously registered parking goal can have a new forward lead-in")
    lead = [x-distance*math.cos(yaw), y-distance*math.sin(yaw), yaw]
    check_lead_in(lead, park["pose"], grid, footprint)
    return leg | dict(goals=[*leg["goals"][:-1], lead, park["pose"]], harvest=park | dict(lead_in=lead))


def terminal_alignment(poses, park, grid, footprint):
    tail, length = [], 0.
    for p in reversed(poses):
        if tail:
            length += math.dist(p[:2], tail[-1][:2])
        tail.append(p)
        if length >= 1.:
            break
    if length < 1.:
        return dict(accepted=False, reason="Need a complete planned final meter")
    x, y, yaw = park
    side = max(abs(-(p[0]-x)*math.sin(yaw)+(p[1]-y)*math.cos(yaw)) for p in tail)
    angle = max(abs(math.remainder(p[2]-yaw, math.tau)) for p in tail)
    block = blocked_segment(grid, tail[::-1], footprint)
    return dict(accepted=block is None and side <= .06 and angle <= .12,
                maximum_lateral_m=side, maximum_yaw_rad=angle, first_blocked_pose=block)


def run(campaign, original, destination, requested):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (DOMAIN, "1"):
        raise RuntimeError("Use the private local Smac planning domain")
    unload = read(original).get("unload_mode") == UNLOAD_MODE
    spec, sites = load_plan(original, unload)
    if not requested or set(requested)-set(sites):
        raise ValueError("Select one or more named original fruit stops in the source plan")
    grid = Grid.read(Path(spec["full_map"]))
    nav = Path(spec["source"])/"rdk/nav2.yaml"
    config = campaign/"nav2_planning.yaml"
    params = yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]
    footprint = json.loads(params["footprint"])
    legs = []
    for leg in spec["legs"]:
        park = leg["harvest"]
        distances = {requested[s] for s in park["sites"] if s in requested} if park else set()
        if len(distances) > 1:
            raise ValueError("Fruits sharing a park must also share its approach")
        legs.append(add_lead_in(leg, next(iter(distances)), grid, footprint) if distances else leg)

    inputs = spec["inputs"] | fingerprints([original, config, nav, grid.path, grid.image_path, Path(__file__)])
    require_hashes(inputs)
    destination.mkdir(parents=True, exist_ok=False)
    outcomes, start = [], spec["start"]
    with contextmanager(planner)(grid, config, start, destination) as ask:
        for leg in legs:
            goals = leg["goals"]
            poses, status, elapsed = ask(start, goals)
            match = path_check(poses, status, goals)
            aligned = None
            if match["accepted"] and leg["harvest"] and "lead_in" in leg["harvest"]:
                aligned = terminal_alignment(poses, leg["harvest"]["pose"], grid, footprint)
            outcomes.append(dict(start=start, goals=goals, poses=poses, native=match, lead_in=aligned,
                                 planning_wall_s=elapsed))
            if not match["accepted"] or (aligned and not aligned["accepted"]):
                break
            start = goals[-1]
    admitted = len(outcomes) == len(legs) and all(
        r["native"]["accepted"] and (r["lead_in"] is None or r["lead_in"]["accepted"]) for r in outcomes)
    proof = destination/"alignment_preflight.json"
    save(proof, dict(inputs=inputs, admitted=admitted, requested=requested, legs=outcomes,
         scope="Original fixed waypoints and fruit poses unchanged. Static map and native path checks only."))
    if admitted:
        out = destination/"capture_pass.json"
        save(out, spec | dict(legs=legs, inputs=inputs | fingerprints([proof])))
        load_plan(out, unload)
    print(json.dumps(dict(admitted=admitted, checked_legs=len(outcomes), total_legs=len(legs))), flush=True)
    return admitted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("campaign", "source", "output"):
        parser.add_argument("--"+arg, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--lead-in", action="append", nargs=2, metavar=("SITE", "METRES"), required=True)
    args = parser.parse_args()
    distances = {site: float(distance) for site, distance in args.lead_in}
    if len(distances) != len(args.lead_in):
        parser.error("Specify each site once")
    if not run(args.campaign, args.source, args.output, distances):
        raise SystemExit(1)
