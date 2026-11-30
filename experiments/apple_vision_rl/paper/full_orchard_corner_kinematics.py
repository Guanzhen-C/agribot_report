"""Compare forward and bidirectional Smac connectivity near a missed original fruit."""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path

import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import load_plan, ordered_passages, read_trace
from .full_orchard_departure_frontier import planar
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid, blocked_segment
from .orchard_smac_preflight import planner


DOMAIN = "86"
MODES = ("DUBIN", "REEDS_SHEPP")
MAX_PARK_ERROR_M = .10
MAX_PARK_YAW = .15


def segments(path):
    """Separate native pose samples by travel direction, not by the yaw sign."""
    result = {"forward_m": 0., "reverse_m": 0., "ambiguous_m": 0., "switches": 0}
    previous = None
    for a, b in zip(path, path[1:]):
        x, y = b[0]-a[0], b[1]-a[1]
        length = math.hypot(x, y)
        if length < 1e-5:
            continue
        yaw = a[2]+.5*math.remainder(b[2]-a[2], math.tau)
        component = (x*math.cos(yaw)+y*math.sin(yaw))/length
        direction = "forward" if component > .35 else "reverse" if component < -.35 else "ambiguous"
        result[direction+"_m"] += length
        if direction == "ambiguous":
            continue
        if previous is not None and previous != direction:
            result["switches"] += 1
        previous = direction
    return result


def inspect(grid, footprint, start, goal, response, *, allow_reverse, via=()):
    path, status, wall = response
    basic = dict(status=status, wall_sec=wall, accepted=False)
    if status != "succeeded" or len(path) < 2:
        return basic
    if (math.dist(path[0][:2], start[:2]) > MAX_PARK_ERROR_M or
            abs(math.remainder(path[0][2]-start[2], math.tau)) > MAX_PARK_YAW):
        return basic | dict(reason="returned_path_changes_start")
    if len(ordered_passages([dict(pose=p, sim_time_sec=i) for i, p in enumerate(path)], via)) != len(via):
        return basic | dict(reason="ordered_required_waypoint_missing")
    endpoint = (math.dist(path[-1][:2], goal[:2]),
                abs(math.remainder(path[-1][2]-goal[2], math.tau)))
    directions = segments(path)
    collision = blocked_segment(grid, path, footprint)
    accepted = (endpoint[0] <= MAX_PARK_ERROR_M and endpoint[1] <= MAX_PARK_YAW and collision is None and
                directions["ambiguous_m"] < .10 and (allow_reverse or directions["reverse_m"] < .03))
    return basic | dict(accepted=accepted, endpoint_error=list(endpoint), blocked_pose=collision, **directions)


def prepare_map(stock, wood, out):
    overlay, projection = stock.collision_projection(wood["vertices_in_world"], wood["triangles"], WOOD_BAND)
    image, definition = out/"offline_wood.pgm", out/"offline_wood.yaml"
    overlay.save(image)
    definition.write_text(yaml.safe_dump(stock.config | dict(image=image.name), sort_keys=False))
    combined = Grid.read(definition)
    if (combined.config["origin"] != stock.config["origin"] or combined.pixels.size != stock.pixels.size or
            combined.config["resolution"] != stock.config["resolution"]):
        raise ValueError("The offline projection must preserve the exact stock raster geometry")
    return combined, projection


def run(a):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (DOMAIN, "1"):
        raise RuntimeError("This diagnostic may only use the isolated, planner-only domain")
    fixed, roster = a.campaign/"fixed_route.json", a.campaign/"route_fruit_inventory.json"
    config = a.campaign/"nav2_planning.yaml"
    plan, sites = load_plan(a.plan, allow_unloading=True)
    route, registry, completed, wood = map(read, (fixed, roster, a.verified, a.wood))
    points = route["waypoints"]
    if len(points) != 23 or points != plan["fixed_waypoints"] or a.site not in sites:
        raise ValueError("Require one original target in the unchanged 23-point mission")
    stock = Grid.read(Path(plan["full_map"]))
    target, = [r for r in registry["rows"] if r["site"] == a.site]
    inputs = (route["inputs"] | registry["inputs"] | completed["inputs"] | plan["inputs"] |
              fingerprints([fixed, roster, config, a.verified, a.plan, a.wood, stock.path, stock.image_path, Path(__file__)]))
    parked = {}
    for part in plan["legs"]:
        park = part["harvest"]
        if park and a.site in park["sites"]:
            parked[tuple(park["pose"])] = dict(source=str(a.plan), pose=park["pose"], previous_chain=True)
    for path in a.terrain:
        geometry = read(path)
        for row in geometry["rows"]:
            if row["site"] != a.site:
                continue
            if row["tree"] != target["tree"]:
                raise ValueError("Terrain candidates must preserve the original fruit identity")
            for p in row["atlas_parks"]:
                parked.setdefault(tuple(p["pose"]), dict(source=str(path), pose=p["pose"], previous_chain=False))
        inputs |= geometry["inputs"] | fingerprints([path])
    starts = [dict(label="before_first", inwards=route["pose"], onwards=points[0:2]),
              dict(label="between_first_second", inwards=points[0], onwards=[points[1]]),
              dict(label="between_second_third", inwards=points[1], onwards=[points[2]])]
    origin, truth = a.reference/"verified_collection.json", a.reference/"nav_truth.jsonl"
    circuit = read(origin)
    hits = ordered_passages(read_trace(truth), points)
    if not circuit["full_route"] or len(hits) != 23:
        raise ValueError("Require a separate, already driven original route around this corner")
    inputs |= circuit["inputs"] | fingerprints([origin, truth])
    require_hashes(inputs)
    profile = yaml.safe_load(config.read_text())
    data = profile["planner_server"]["ros__parameters"]["GridBased"]
    if data["motion_model_for_search"] != MODES[0]:
        raise ValueError("Keep the original forward controller configuration intact")
    footprint = json.loads(profile["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    a.output.mkdir(parents=True, exist_ok=False)
    combined, projection = prepare_map(stock, wood, a.output)
    tests, paths = [], {}
    for mode in MODES:
        local = a.output/mode.lower()
        local.mkdir()
        data["motion_model_for_search"] = mode
        param = local/"diagnostic_nav.yaml"
        param.write_text(yaml.safe_dump(profile, sort_keys=False))
        inputs |= fingerprints([param])
        with contextmanager(planner)(combined, param, route["pose"], local) as query:
            for p in parked.values():
                for span in starts:
                    start, goals = span["inwards"], span["onwards"]
                    pose = p["pose"]
                    record = dict(mode=mode, span=span["label"], park=p)
                    tests.append(record)
                    if not combined.covers_footprint(pose, footprint):
                        record.update(accepted=False, reason="static_park_footprint")
                        continue
                    ingress = query(start, [pose])
                    record["ingress"] = inspect(combined, footprint, start, pose, ingress,
                                                allow_reverse=mode!=MODES[0])
                    if not record["ingress"]["accepted"]:
                        record["accepted"] = False
                        continue
                    departure = query(pose, goals)
                    record["departure"] = inspect(combined, footprint, pose, goals[-1], departure,
                                                  allow_reverse=mode!=MODES[0], via=goals[:-1])
                    record["accepted"] = record["departure"]["accepted"]
                    if record["accepted"]:
                        paths[str(len(tests)-1)] = dict(ingress=ingress[0], departure=departure[0])
        print(json.dumps(dict(mode=mode, parks=len(parked), links=sum(t["accepted"] for t in tests if t["mode"]==mode))), flush=True)
    inputs |= fingerprints([combined.path, combined.image_path])
    require_hashes(inputs)
    save(a.output/"corner_connectivity.json", dict(inputs=inputs, site=a.site, projection=projection,
        min_turning_radius_m=data["minimum_turning_radius"], tests=tests, clear_paths=paths,
        scope="Isolated local connectivity around the fixed route with an additional wood mask; no new drive or pickup. "
              "The live forward-only model and map were not changed. A finite miss does not rule out the original fruit."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "plan", "verified", "reference", "wood", "output"):
        parser.add_argument("--"+name, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--terrain", type=lambda s: Path(s).resolve(), action="append", default=[])
    parser.add_argument("--site", required=True)
    run(parser.parse_args())
