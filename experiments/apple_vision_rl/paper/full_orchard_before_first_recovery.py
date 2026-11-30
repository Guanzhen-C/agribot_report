"""Preserve the stock mission while moving an optional headland pick before point one."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path

import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_aligned_plan import add_lead_in
from .full_orchard_collect import ordered_passages, read_trace
from .full_orchard_corner_kinematics import DOMAIN, inspect
from .full_orchard_departure_frontier import (LENGTHS_M, departure_starts, finish_plan, guide_candidates)
from .full_orchard_pass_queue import path_check
from .joint_stations import read, save
from .mobile_map import Grid
from .orchard_smac_preflight import planner


def modeled_passes(path, required):
    return ordered_passages([dict(pose=pose, sim_time_sec=i) for i, pose in enumerate(path)], required)


def corner_prefix(path, points, number):
    hits = modeled_passes(path, points[:number])
    return path[:hits[-1]["sim_time_sec"]+1] if len(hits) == number else []


def run(a):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (DOMAIN, "1"):
        raise RuntimeError("Route admission is planner-only")
    source = a.proof.parent
    proof, register = read(a.proof), read(a.register)
    fixed, config = a.campaign/"fixed_route.json", a.campaign/"nav2_planning.yaml"
    route, roster = read(fixed), read(a.campaign/"route_fruit_inventory.json")
    points = route["waypoints"]
    assert len(points) == 23 and [r["pose"] for r in roster["anchors"]] == points
    assert a.site == proof["site"]
    evidence, = [r for r in proof["tests"] if r["park"]["previous_chain"] and r["mode"] == "DUBIN" and
                 r["accepted"] and r["span"] == "before_first"]
    station, = [r for r in register["candidates"] if r["site"] == a.site and
                r["park"]["pose"] == evidence["park"]["pose"]]
    original = Grid.read(Path(route["map"]))
    stock = Grid.read(source/"offline_wood.yaml")
    if stock.config["origin"] != original.config["origin"] or stock.pixels.size != original.pixels.size:
        raise ValueError("The wood diagnostic raster must align with the unchanged map")
    terminal, trace_file = a.reference/"verified_collection.json", a.reference/"nav_truth.jsonl"
    previous, trace = read(terminal), read_trace(trace_file)
    if not previous["full_route"] or len(ordered_passages(trace, points)) != 23:
        raise ValueError("Use an independently driven original full route")
    config_data = yaml.safe_load(config.read_text())
    footprint = json.loads(config_data["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    pins = proof["inputs"] | register["inputs"] | route["inputs"] | roster["inputs"] | previous["inputs"]
    pins |= fingerprints([a.proof, a.register, fixed, config, terminal, trace_file, original.path,
                          original.image_path, stock.path, stock.image_path, Path(__file__)])
    require_hashes(pins)
    park = station["park"] | dict(sites=[a.site])
    target = park["pose"]
    starts = departure_starts(park, station["bases"], register["drift_samples"])
    a.output.mkdir(parents=True, exist_ok=False)
    ingress, egress, path_samples = [], [], {}
    chosen_in = chosen_out = None
    entry = dict(passes=[], goals=[target], harvest=park)
    fields = original, stock
    with contextmanager(planner)(original, config, route["pose"], a.output) as query:
        for length in (None, *LENGTHS_M):
            try:
                trial = entry if length is None else add_lead_in(entry, length, original, footprint)
            except ValueError as error:
                ingress.append(dict(length=length, error=str(error)))
                continue
            response = query(route["pose"], trial["goals"])
            accepted = inspect(stock, footprint, route["pose"], target, response, allow_reverse=False)
            prior_point = bool(modeled_passes(response[0], points[:1]))
            ingress.append(dict(length=length, prematurely_passed_point_one=prior_point, result=accepted))
            if accepted["accepted"] and not prior_point:
                chosen_in = trial
                path_samples["ingress"] = response[0]
                break
        if chosen_in:
            guides = list(guide_candidates(target, 3.5, trace, fields, footprint))[:12]
            for guide in (None, *guides):
                goals = points if guide is None else [guide, *points]
                bundle = []
                egress.append(dict(guide=guide, starts=bundle))
                for start in starts:
                    response = query(start, goals)
                    native = path_check(response[0], response[1], goals)
                    clipped = corner_prefix(response[0], points, 2)
                    corner = (inspect(stock, footprint, start, clipped[-1], (clipped, response[1], response[2]),
                                      allow_reverse=False) if clipped else dict(accepted=False))
                    path_ok = native["accepted"] and corner["accepted"]
                    bundle.append(dict(start=start, native=native, status=response[1],
                                       corner=corner, accepted=path_ok))
                    if not path_ok:
                        break
                    if start == starts[0]:
                        path_samples["departure"] = clipped
                if len(bundle) == len(starts) and all(r["accepted"] for r in bundle):
                    chosen_out = dict(guide=guide, goals=goals, passes=list(range(1,24)), harvest=None)
                    break
    authority = a.output/"stock_forward_checks.json"
    save(authority, dict(inputs=pins, site=a.site, ingress=ingress, egress=egress,
                         retained_path_samples=path_samples,
                         approved=chosen_in is not None and chosen_out is not None,
                         scope="Offers only an unchanged-map forward route with the optional pick before point one."))
    if not chosen_in or not chosen_out:
        print(json.dumps(dict(approved=False, ingress_ok=chosen_in is not None, egress_options=len(egress))), flush=True)
        return
    if chosen_out["guide"] is not None:
        chosen_in = chosen_in | dict(harvest=chosen_in["harvest"] | dict(rejoin=chosen_out["guide"]))
    chosen_out.pop("guide")
    bound = pins | fingerprints([authority])
    plan = finish_plan(a.output/"admitted", [chosen_in, chosen_out], [station], route, register["bias"], bound)
    save(a.output/"frontier.json", dict(inputs=bound | fingerprints([plan]),
         passes=[dict(plan=str(plan), sites=[a.site], inputs=fingerprints([plan]))],
         scope="Preserved original 23 ordered points; the confirmed original fruit is harvested before point one."))
    print(json.dumps(dict(approved=True, plan=str(plan), origins=len(starts))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("proof", "register", "campaign", "reference", "output"):
        parser.add_argument("--"+key, type=lambda x: Path(x).resolve(), required=True)
    parser.add_argument("--site", required=True)
    run(parser.parse_args())
