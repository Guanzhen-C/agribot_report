"""Requalify one measured transit failure without changing the orchard or its goals."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import yaml

from . import full_orchard_collect as collect
from . import full_orchard_departure_frontier as departure
from . import full_orchard_witnessed_unload as witnessed
from .approach_capture import fingerprints, require_hashes
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid, blocked_segment


TRANSIT_GOAL = 5
TRANSIT_POINTS = (5, 6)
SITE = "background_158"
CONTROL = {"FollowPath.vx_max": .20, "FollowPath.vx_std": .10}


def isolated_legs(spec):
    pick, remainder = spec["legs"]
    if pick["passes"] != [1, 2] or remainder["passes"] != list(range(3, 24)) or remainder["harvest"]:
        raise ValueError("Use the already measured original 158 approach and untouched required goals")
    if len(remainder["goals"]) != len(remainder["passes"]):
        raise ValueError("Cannot discard existing approved egress guides")
    return [pick, *(dict(goals=remainder["goals"][part], passes=remainder["passes"][part], harvest=None)
                   for part in (slice(0, 2), slice(2, 4), slice(4, None)))]


def declared_phase(spec):
    protocol = spec["corridor_retry"]
    if protocol["waypoints"] != list(TRANSIT_POINTS) or protocol["mppi"] != CONTROL:
        raise ValueError("Only the signed private MPPI transit experiment may change a tracking profile")
    number, leg = next((i, row) for i, row in enumerate(spec["legs"], 1) if row["passes"] == list(TRANSIT_POINTS))
    if leg["harvest"] or spec["legs"][number-2]["passes"][-1] != TRANSIT_GOAL-1:
        raise ValueError("Slow transit must be separate from grasping and start after the previous mandatory waypoint")
    return f"collection_{number:03d}"


def possible_starts(goal, traces, fields, footprint):
    result = [goal]
    for shifts in ((-.17, 0., 0.), (.17, 0., 0.), (-.10, .08, .06), (-.10, -.08, -.06)):
        pose = departure.shifted(goal, shifts)
        if not all(f.covers_footprint(pose, footprint) for f in fields):
            raise ValueError("A bounded continuation pose does not clear both stock collision maps")
        result.append(pose)
    for trace in traces:
        choices = [departure.planar(row["pose"]) for row in trace if math.dist(row["pose"][:2], goal[:2]) <= .25]
        close = [p for p in choices if abs(math.remainder(p[2]-goal[2], math.tau)) <= .18
                 and all(field.covers_footprint(p, footprint) for field in fields)]
        if close:
            result.append(min(close, key=lambda p: math.dist(p[:2], goal[:2])))
    return result


def corridor_margin(path, x, y, fields, footprint):
    subset = [p for p in path if abs(p[0]-x) <= 2.60 and abs(p[1]-y) <= .85]
    continuous = (len(subset) >= 2 and subset[0][0] < x-2.30 and subset[-1][0] > x+2.30 and
                  all(0. < b[0]-a[0] < .24 for a, b in zip(subset, subset[1:])))
    collision = [[blocked_segment(f, [departure.shifted(p, (0., lateral, yaw)) for p in subset], footprint)
                  for f in fields] for lateral, yaw in ((0., 0.), (.075, .045), (-.075, -.045))]
    return dict(accepted=continuous and all(p is None for side in collision for p in side),
                samples=len(subset), checked_drift_m=.075, first_blocked=collision)


def preflight(a):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (departure.DOMAIN, "1"):
        raise RuntimeError("Use the isolated stock Smac planning domain")
    campaign, failed = a.campaign, a.failed
    fixed, config = campaign / "fixed_route.json", campaign / "nav2_planning.yaml"
    route, authority, mission, snapshot, drift = map(read, (fixed, failed / "capture_protocol.json",
        failed / "mission.json", a.snapshot, a.drift))
    plan = Path(authority["plan"])
    spec, names = collect.load_plan(plan, allow_unloading=True)
    raw = failed / "nav_truth.jsonl"
    trace = collect.read_trace(raw)
    witnessed, = [p for p in snapshot["passes"] if p["run"] == str(failed)]
    park = spec["legs"][0]["harvest"]
    if (names != [SITE] or mission["status"] != "failed" or mission["physical_can"] is not False or
            [p["site"] for p in mission["captures"]] != [SITE] or witnessed["state"] != "failed" or
            len(witnessed["waypoint_passes"]) != TRANSIT_GOAL-1 or spec["fixed_waypoints"] != route["waypoints"]):
        raise ValueError("Start from the audited pick and failed original 4-to-5 transit, not another orchard")
    stock = Path(route["source"])
    nav = stock / "rdk/nav2.yaml"
    fp = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    grid = Grid.read(Path(route["map"]))
    forest = read(a.wood)
    pixels, *_ = grid.collision_projection(forest["vertices_in_world"], forest["triangles"], WOOD_BAND)
    fields = grid, replace(grid, pixels=pixels)
    paths = [Path(__file__), fixed, config, raw, nav, plan, a.wood, a.snapshot, a.drift,
             failed / "mission.json", failed / "capture_protocol.json", grid.path, grid.image_path]
    pins, good = spec["inputs"] | route["inputs"] | snapshot["inputs"] | drift["inputs"], []
    for reference in a.reference:
        proof, nav_trace = reference / "verified_collection.json", reference / "nav_truth.jsonl"
        verified, actual = read(proof), collect.read_trace(nav_trace)
        if not verified["full_route"] or len(collect.ordered_passages(actual, route["waypoints"])) != 23:
            raise ValueError("Unchanged original 23-waypoint reference required")
        good.append(actual)
        pins |= verified["inputs"]
        paths.extend([proof, nav_trace])
    pins |= fingerprints(paths)
    require_hashes(pins)
    x, y = trace[-1]["pose"][:2]
    if not .30 < abs(y-route["waypoints"][TRANSIT_GOAL-1][1]) < .80:
        raise ValueError("Failure location is not the measured drifted corridor")
    depart_at = next(e["sim_time"] for e in mission["events"] if e["event"] == "planning" and
                     e.get("phase") == "collection_002")
    measured = min(trace, key=lambda p: abs(p["sim_time_sec"]-depart_at))
    if abs(measured["sim_time_sec"]-depart_at) > .18:
        raise ValueError("No timely observed start for the old loaded departure")
    start_sets = [[route["pose"]], departure.departure_starts(park, [*park["models"][:3], measured["pose"]],
        drift["drift_samples"]), *(possible_starts(route["waypoints"][i-1], good, fields, fp) for i in (4, 6))]
    legs = isolated_legs(spec)
    a.output.mkdir(parents=True, exist_ok=False)
    reviews = []
    with contextmanager(departure.planner)(grid, config, route["pose"], a.output) as query:
        for i, (leg, starts) in enumerate(zip(legs, start_sets, strict=True)):
            margin = []

            def screened(start, goals):
                path, status, wall = query(start, goals)
                if leg["passes"] == list(TRANSIT_POINTS):
                    margin.append(corridor_margin(path, x, route["waypoints"][TRANSIT_GOAL-1][1], fields, fp))
                return path, status, wall

            passed, rows = departure.native_leg(screened, starts, leg["goals"], fields, fp,
                                                parking=park["pose"] if i == 0 else None, departure=i > 0)
            passed = passed and all(m["accepted"] for m in margin)
            reviews.append(dict(passes=leg["passes"], accepted=passed, native=rows, margin=margin))
            print(json.dumps(dict(leg=i+1, checked=len(rows), accepted=passed)), flush=True)
    review = a.output / "transit_preflight.json"
    save(review, dict(inputs=pins, measured_failed_pose=trace[-1]["pose"], tests=reviews,
                      scope="Physical orchard evidence constrains the planning experiment; not a new drive."))
    if not all(r["accepted"] for r in reviews):
        return
    accepted = a.output / "capture_pass.json"
    save(accepted, spec | dict(inputs=pins | fingerprints([review]), legs=legs,
                              corridor_retry=dict(waypoints=list(TRANSIT_POINTS), mppi=CONTROL)))
    fresh, selected = collect.load_plan(accepted, allow_unloading=True)
    if selected != names or declared_phase(fresh) != "collection_003":
        raise ValueError("Certified continuation did not preserve the original capture and required points")
    save(a.output / "frontier.json", dict(inputs=fresh["inputs"] | fingerprints([accepted]),
         passes=[dict(sites=names, plan=str(accepted), inputs=fingerprints([accepted]))]))


def capture(plan, wood, output, fixed_plugin, brake_plugin):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (collect.DOMAIN, "1"):
        raise RuntimeError("This trial never controls deployed vehicles")
    spec, names = collect.load_plan(plan, allow_unloading=True)
    phase = declared_phase(spec)
    if names != [SITE]:
        raise ValueError("Use the exactly preflighted research capture only")
    drive, store = collect.collect_route, collect.save

    def scoped(engine, mission, live, *args, **kwargs):
        if live != spec or mission.report["physical_can"] is not False:
            raise ValueError("Live mission, accepted map or software-only state changed")
        navigate = mission.navigate_profile

        def profile(current, points, server, params):
            if current == phase:
                if points != [spec["fixed_waypoints"][i-1] for i in TRANSIT_POINTS] or server != "/controller_server":
                    raise ValueError("Do not change tracking parameters outside the isolated original transit leg")
                params = params | CONTROL
            return navigate(current, points, server, params)

        with patch.object(mission, "navigate_profile", profile):
            return drive(engine, mission, live, *args, **kwargs)

    def archived(path, data):
        if path == output / "capture_protocol.json":
            data = data | dict(corridor_retry=spec["corridor_retry"],
                               inputs=data["inputs"] | fingerprints([Path(__file__)]))
        return store(path, data)

    with patch.object(collect, "collect_route", scoped), patch.object(collect, "save", archived):
        witnessed.run(plan, wood, output, fixed_plugin, brake_plugin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode")
    check, live = sub.add_parser("preflight"), sub.add_parser("capture")
    for command, names in ((check, ("campaign", "failed", "snapshot", "drift", "wood", "output", "reference")),
                           (live, ("plan", "wood", "output", "fixed-plugin", "brake-plugin"))):
        for name in names:
            command.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True,
                                 **({"action": "append"} if name == "reference" else {}))
    a = parser.parse_args()
    if a.mode == "preflight":
        preflight(a)
    elif a.mode == "capture":
        capture(a.plan, a.wood, a.output, a.fixed_plugin, a.brake_plugin)
    else:
        parser.error("Specify preflight or capture")
