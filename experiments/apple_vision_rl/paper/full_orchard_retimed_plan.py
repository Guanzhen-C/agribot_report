"""Combine proved original stops to collect new low-speed trajectories, not new identities."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
import math
import os
from pathlib import Path

import yaml

from . import full_orchard_departure_frontier as departure
from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import load_plan, read_trace
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid
from .orchard_smac_preflight import DOMAIN, planner


REPLAY_SITES = {"background_83", "background_326", "background_613"}


def actual_departure(run, site):
    mission = read(run / "mission.json")
    events = mission["events"]
    index, = [i for i, row in enumerate(events) if row["event"] == "collection_pick_verified" and row["site"] == site]
    planning = next(row for row in events[index+1:] if row["event"] == "planning")
    stamp = planning["sim_time"]
    points = [r for r in read_trace(run / "nav_truth.jsonl") if abs(r["sim_time_sec"]-stamp) <= .38
              and max(map(abs, r["drive_command"])) < .01 and abs(r["measured_twist"][0]) <= .035
              and abs(r["measured_twist"][1]) <= .05]
    if not points:
        raise ValueError(f"Missing measured stopped departure evidence for {site}")
    row = min(points, key=lambda r: abs(r["sim_time_sec"]-stamp))
    return tuple(departure.planar(row["pose"]))


def replay_setup(runs, fixed, names, drift):
    known, pins = {}, {}
    for run in runs:
        capture_p, proof_p = run / "capture_protocol.json", run.parent / "verified_snapshot.json"
        capture, receipt = read(capture_p), read(proof_p)
        proof, = [p for p in receipt["passes"] if p["run"] == str(run) and p["state"] == "complete_route"
                  and [w["waypoint"] for w in p["waypoint_passes"]] == list(range(1,24))]
        path = Path(capture["plan"])
        plan, _ = load_plan(path, allow_unloading=True)
        if plan["fixed_waypoints"] != fixed["waypoints"] or plan["source"] != fixed["source"]:
            raise ValueError("Do not change the 23 original waypoints or the orchard setup")
        hint_path = Path(plan["teacher_hints"])
        hints = read(hint_path)
        if hints["bias"]["perturbation"] != 0:
            raise ValueError("The source plan does not use the stock measured arrival side")
        pins |= receipt["inputs"] | plan["inputs"] | capture["inputs"] | fingerprints([proof_p, capture_p, path, hint_path])
        for leg in plan["legs"]:
            harvest = leg.get("harvest")
            if not harvest:
                continue
            site, = harvest["sites"]
            if site not in names or site not in proof["picks"]:
                continue
            if site in known:
                raise ValueError("Ambiguous duplicated replay reference")
            park = {k:v for k,v in harvest.items() if k not in {"sites", "lead_in", "rejoin"}}
            starts = departure.departure_starts(park, park["models"][:3], drift)
            starts = list(dict.fromkeys([actual_departure(run,site), *starts]))
            known[site] = dict(site=site, park=park, bases=park["models"][:3], starts=starts,
                               lead_m=math.dist(harvest["pose"][:2], harvest["lead_in"][:2]),
                               guide=harvest.get("rejoin"), depth=hints["depths"].get(site),
                               hints=hints["hints"][site]["options"], source=str(run))
    if set(known) != names:
        raise ValueError("Missing a fully witnessed original replay site")
    return sorted(known.values(), key=lambda x: x["park"]["arc_m"]), pins


def run(args):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (DOMAIN, "1"):
        raise RuntimeError("Use the private native planner")
    root, out = args.campaign, args.output
    fixed_p, inventory_p, planning = root/"fixed_route.json", root/"route_fruit_inventory.json", root/"nav2_planning.yaml"
    fixed, stock, calibration, wood = map(read, (fixed_p, inventory_p, args.drift, args.wood))
    options, sources = replay_setup(args.reference, fixed, REPLAY_SITES, calibration["drift_samples"])
    tree = {r["site"]:r["tree"] for r in stock["rows"]}
    if len({tree[r["site"]] for r in options}) != len(options) or {tree[r["site"]] for r in options}&{22,214,237}:
        raise ValueError("Keep the recent independent continuous test trees out of the replay training cohort")
    for option in options:
        option["tree"] = tree[option["site"]]
    nav = Path(fixed["source"])/"rdk/nav2.yaml"
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    original = Grid.read(Path(fixed["map"]))
    projected, *_ = original.collision_projection(wood["vertices_in_world"], wood["triangles"], WOOD_BAND)
    fields = original, replace(original, pixels=projected)
    pins = sources | fixed["inputs"] | stock["inputs"] | calibration["inputs"] | fingerprints(
        [Path(__file__), fixed_p, inventory_p, planning, args.drift, args.wood, nav, original.path, original.image_path])
    require_hashes(pins)
    out.mkdir(parents=True, exist_ok=False)
    passed, validation = {}, []
    with contextmanager(planner)(original, planning, fixed["pose"], out) as query:
        def check_group(items):
            index = tuple(item["site"] for item in items)
            legs, order = departure.materialize(stock["anchors"], items, original, footprint)
            previous, starts, details = None, [fixed["pose"]], []
            for i, leg in enumerate(legs):
                park = leg.get("harvest")
                passed_leg, raw = departure.native_leg(query, starts, leg["goals"], fields, footprint,
                    parking=park["pose"] if park else None, guide=previous["guide"] if previous else None,
                    departure=previous is not None)
                details.append(dict(leg=i+1, passed=passed_leg, raw=raw))
                if not passed_leg:
                    validation.append(dict(sites=index, legs=details, passed=False))
                    return False
                if park:
                    previous = order[i]
                    starts = previous["starts"]
            validation.append(dict(sites=index, legs=details, passed=True))
            passed[index] = legs
            return True

        groups, deferred = departure.pack(options, 3, check_group)
    report = out/"route_rechecks.json"
    save(report, dict(checks=validation, inputs=pins, deferred=[p["site"] for p in deferred]))
    bound = pins | fingerprints([report])
    require_hashes(bound)
    final = []
    for i, group in enumerate(groups, 1):
        index = tuple(p["site"] for p in group)
        path = departure.finish_plan(out/f"sealed_{i:02d}", passed[index], group, fixed, calibration["bias"], bound)
        final.append(dict(plan=str(path), sites=index, inputs=fingerprints([path])))
    save(out/"replay_frontier.json", dict(passes=final, inputs=bound, deferred=[p["site"] for p in deferred],
         scope="Exact untouched orchard; repeated original fruits for continuous motion diversity, not new identities."))
    print(json.dumps(dict(plans=[x["sites"] for x in final], deferred=[p["site"] for p in deferred])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "drift", "wood", "output"):
        p.add_argument("--"+name, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--reference", type=lambda s: Path(s).resolve(), action="append", required=True)
    run(p.parse_args())
