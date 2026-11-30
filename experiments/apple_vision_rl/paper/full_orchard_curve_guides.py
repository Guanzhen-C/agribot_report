"""Propose checked stock-map vias from a separately solved corner path."""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path

import numpy as np
import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_before_first_recovery import corner_prefix
from .full_orchard_corner_kinematics import DOMAIN, inspect
from .full_orchard_departure_frontier import departure_starts
from .full_orchard_pass_queue import path_check
from .joint_stations import read, save
from .mobile_map import Grid
from .orchard_smac_preflight import planner


def samples_on(path, fractions):
    lengths = np.r_[0., np.cumsum([math.dist(a[:2], b[:2]) for a, b in zip(path, path[1:])])]
    if lengths[-1] < .9:
        return []
    out = []
    for ratio in fractions:
        i = int(np.argmin(abs(lengths-lengths[-1]*ratio)))
        if lengths[i] < .45 or lengths[-1]-lengths[i] < .45:
            continue
        if not out or math.dist(out[-1][:2], path[i][:2]) > .45:
            out.append(path[i])
    return out


def menus(path, first):
    matching = [(math.dist(p[:2], first[:2]), i) for i, p in enumerate(path)
                if abs(math.remainder(p[2]-first[2], math.tau)) < .15]
    error, pivot = min(matching, default=(math.inf, 0))
    if error > .12 or not 0 < pivot < len(path)-1:
        raise ValueError("The separate forward path did not align at the original first waypoint")
    earlier, later = path[:pivot+1], path[pivot:]
    before = ((.23, .48, .71, .89), (.13, .33, .53, .72, .88), (.29, .57, .78),
              (.25, .51, .73), (.36, .63, .86), (.47, .76), (.62, .84))
    variants, seen = [], set()
    for pr in before:
        a = samples_on(earlier, pr)
        for tail in ((.29, .63), (.47,), ()):
            b = samples_on(later, tail)
            key = tuple(map(tuple, a+b)), len(a)
            if a and key not in seen:
                variants.append(dict(before_one=a, before_two=b))
                seen.add(key)
    return variants


def run(a):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (DOMAIN, "1"):
        raise RuntimeError("Only the isolated planner may derive corner via points")
    fixed, config = a.campaign/"fixed_route.json", a.campaign/"nav2_planning.yaml"
    route, projected, direct, registered = map(read, (fixed, a.projected, a.direct, a.register))
    if projected["site"] != direct["site"] or len(route["waypoints"]) != 23 or direct["approved"]:
        raise ValueError("Use the actual case with a witnessed stock ingress and an unresolved exit")
    if not any(r["result"]["accepted"] and not r["prematurely_passed_point_one"]
               for r in direct["ingress"] if "result" in r):
        raise ValueError("A separate stock-map ingress proof is required")
    index, row = next((i,r) for i,r in enumerate(projected["tests"]) if r["accepted"] and r["mode"]=="DUBIN" and
                      r["span"]=="before_first" and r["park"]["previous_chain"])
    points = route["waypoints"]
    station, = [r for r in registered["candidates"] if r["site"]==projected["site"] and
                r["park"]["pose"]==row["park"]["pose"]]
    geometry_path = projected["clear_paths"][str(index)]["departure"]
    original = Grid.read(Path(route["map"]))
    overlay = Grid.read(a.projected.parent/"offline_wood.yaml")
    if (overlay.config["origin"] != original.config["origin"] or overlay.pixels.size != original.pixels.size or
            overlay.config["resolution"] != original.config["resolution"]):
        raise ValueError("The conservative comparison map must line up with the stock map")
    footprint = json.loads(yaml.safe_load(config.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    starts = departure_starts(station["park"], station["bases"], registered["drift_samples"])
    cases = menus(geometry_path, points[0])
    pins = route["inputs"] | projected["inputs"] | direct["inputs"] | registered["inputs"]
    pins |= fingerprints([fixed, config, a.projected, a.direct, a.register, original.path, original.image_path,
                          overlay.path, overlay.image_path, Path(__file__)])
    require_hashes(pins)
    a.output.mkdir(parents=True, exist_ok=False)
    reports, choice = [], None
    with contextmanager(planner)(original, config, route["pose"], a.output) as query:
        for i, links in enumerate(cases):
            corner_goals = [*links["before_one"], points[0], *links["before_two"], points[1]]
            goals = [*corner_goals, *points[2:]]
            checked = []
            for start in starts:
                path, status, wall = query(start, corner_goals)
                local = inspect(overlay, footprint, start, points[1], (path, status, wall),
                                allow_reverse=False, via=corner_goals[:-1])
                tested = dict(start=start, corner=local, accepted=False)
                checked.append(tested)
                if not local["accepted"]:
                    break
                result = query(start, goals)
                remainder = path_check(result[0], result[1], goals)
                prefix = corner_prefix(result[0], points, 2)
                full = (inspect(overlay, footprint, start, prefix[-1], (prefix, result[1], result[2]),
                                allow_reverse=False) if prefix else dict(accepted=False))
                tested.update(required_route=remainder, full_route_corner=full,
                              accepted=remainder["accepted"] and full["accepted"])
                if not tested["accepted"]:
                    break
            reports.append(dict(guide_index=i, links=links, checked=checked))
            if len(checked)==len(starts) and all(r["accepted"] for r in checked):
                choice = dict(guides=links, full_goals=goals, starts=starts,
                              corner_goals=corner_goals, station=station,
                              required=points, completed_corner_checks=checked)
                break
    save(a.output/"curve_guide_checks.json", dict(inputs=pins, site=projected["site"], reports=reports,
             approved=choice, route_start=route["pose"],
             scope="Original-map forward plans with additional vias only. No physical authorization until a live path guard."))
    print(json.dumps(dict(site=projected["site"], tried=len(reports), admitted=choice is not None,
                          starts=len(starts), longest_replay=max((len(r["checked"]) for r in reports),default=0))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("campaign", "projected", "direct", "register", "output"):
        parser.add_argument("--"+key, type=lambda x: Path(x).resolve(), required=True)
    run(parser.parse_args())
