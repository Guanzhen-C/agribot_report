"""Order the native teacher's live checks using measured arrival and MoveIt evidence."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

import numpy as np
import yaml

from . import full_orchard_collect as collect
from .approach_capture import fingerprints, require_hashes
from .full_orchard_arm_preflight import PERTURBATIONS, SCHEMA as ARM
from .full_orchard_coverage import SCHEMA as COVERAGE
from .full_orchard_grouped_parks import passing_perturbations, station_key
from .full_orchard_rolling_campaign import audit_terminal, lane_index, queue_options, select_batch
from .joint_stations import read, save
from .mobile_map import Grid


SCHEMA = "original-route-arrival-calibrated-teacher-v1"


def measured_arrivals(events, parks):
    for row in events:
        if row["event"] != "paper_parking_observed":
            continue
        x, y, yaw = row["requested_xy_yaw"]
        if (x, y, yaw) not in parks:
            raise ValueError("An observed parking event does not belong to the prior plan")
        a, b, *_ = row["base_in_world"]
        if not all(map(math.isfinite, [x, y, yaw, a, b])):
            raise ValueError("Arrival observations must be finite")
        along = math.cos(yaw)*(a-x) + math.sin(yaw)*(b-y)
        lateral = -math.sin(yaw)*(a-x) + math.cos(yaw)*(b-y)
        yield dict(request=row["requested_xy_yaw"], base=row["base_in_world"], along_m=along, lateral_m=lateral)


def arrival_sign(rows):
    offsets = [row["along_m"] for row in rows]
    if len(offsets) < 6:
        raise ValueError("Need at least six witnessed original-route arrivals")
    typical = median(offsets)
    same_side = sum(value*typical > 0. for value in offsets)
    if abs(typical) < .025 or same_side/len(offsets) < .85:
        raise ValueError("No clear directional arrival bias; do not force an arm perturbation preference")
    sign, = [i for i, (along, _) in enumerate(PERTURBATIONS) if along*typical > 0.]
    return dict(perturbation=sign, median_m=typical, same_side=same_side, count=len(offsets),
                range_m=[min(offsets), max(offsets)])


def hints_for(legs, reports, bias):
    evidence = {}
    for report in reports:
        for row in report["results"]:
            for p in row["passing"]:
                angle = tuple(map(float, p["angle"]))
                if len(angle) != 2 or not all(map(math.isfinite, angle)) or abs(angle[0]) > math.pi or abs(angle[1]) >= math.pi/2:
                    raise ValueError("Invalid approach held in the native arm proof")
                if bias in passing_perturbations(p):
                    evidence.setdefault((row["site"], station_key(p["park"])), {})[angle] = p["estimated_base"]
    hints = {}
    for row in legs:
        park = row["harvest"]
        if park:
            for site in park["sites"]:
                chosen = evidence.get((site, station_key(park)))
                if chosen:
                    hints[site] = dict(request=park["pose"], options=[dict(angle=a, checked_base=base)
                                                                   for a, base in list(chosen.items())[:2]])
    return hints


def prioritize(native, frame, options, target, shoulder, stem):
    checked = set()
    stem = np.asarray(stem, dtype=float)
    if np.linalg.norm(stem) <= 1e-8:
        raise ValueError("No usable stem axis for a live approach check")
    stem = stem / np.linalg.norm(stem)
    target, shoulder = np.asarray(target, dtype=float), np.asarray(shoulder, dtype=float)
    for a in options:
        azimuth, elevation = a["angle"]
        direction, q = frame(target, shoulder, stem, azimuth, elevation)
        checked.add((azimuth, elevation))
        yield azimuth, elevation, target-.035*direction, q
    for candidate in native(target, shoulder, stem):
        if candidate[:2] not in checked:
            yield candidate


def past_evidence(runs, calibration=None):
    visits, observations, inputs = [], [], {}
    selected = set(runs) if calibration is None else set(calibration)
    if not selected <= set(runs):
        raise ValueError("Calibration is a subset of the audited prior drives")
    for run in dict.fromkeys(runs):
        checked, audit = audit_terminal(run)
        visits.extend(checked)
        inputs |= audit
        if run not in selected:
            continue
        arm_path = run/"harvest.json"
        actual_plan = read(Path(read(run/"capture_protocol.json")["plan"]))
        parks = {tuple(leg["harvest"]["pose"]) for leg in actual_plan["legs"] if leg["harvest"]}
        observations.extend(row | dict(run=str(run)) for row in measured_arrivals(read(arm_path)["events"], parks))
        inputs |= fingerprints([arm_path])
    return visits, observations, inputs


def arm_reports(reports):
    arm = [read(p) for p in reports]
    inputs = fingerprints(reports)
    for r in arm:
        if r["schema"] != ARM:
            raise ValueError("Only native loaded arm preflight results can shape the live search order")
        inputs |= r["inputs"]
    return arm, inputs


def prepare(args):
    source = args.campaign/"fixed_route.json"
    route, cover = read(source), read(args.coverage)
    if (len(route["waypoints"]) != 23 or cover["schema"] != COVERAGE or
            [r["pose"] for r in cover["full_waypoints"]] != route["waypoints"]):
        raise ValueError("Use the full original orchard route")
    visits, arrivals, actual = past_evidence(args.run, args.calibrate_run or None)
    bias = arrival_sign(arrivals)
    arm, arm_inputs = arm_reports(args.arm)
    filtered = [r | dict(results=[x | dict(passing=[p for p in x["passing"] if
                  bias["perturbation"] in passing_perturbations(p)]) for x in r["results"]]) for r in arm]
    trace_file, proof_file = args.reference/"nav_truth.jsonl", args.reference/"verified_collection.json"
    proof, trace = read(proof_file), collect.read_trace(trace_file)
    if not proof["full_route"] or len(collect.ordered_passages(trace, route["waypoints"])) != 23:
        raise ValueError("Measure the candidate lane against a complete driven 23-point reference")
    lane, headings = lane_index([trace])
    grid = Grid.read(Path(route["map"]))
    nav = Path(route["source"])/"rdk/nav2.yaml"
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    inputs = actual | arm_inputs | route["inputs"] | cover["inputs"] | proof["inputs"] | fingerprints(
        [source, args.coverage, trace_file, proof_file, grid.path, grid.image_path, nav, Path(__file__)])
    require_hashes(inputs)
    book = queue_options(cover, filtered, visits, lane, headings, grid, footprint, args.max_lane_gap)
    allowed = {row["site"]: row for row in book if row["parks"]}
    selected = []

    def spaced(row):
        return [p for p in row["parks"] if all(abs(p["arc_m"]-q["arc_m"]) >= 8. for r in selected for q in r["parks"])]

    for site in dict.fromkeys(args.prefer):
        if site in allowed and (options := spaced(allowed[site])) and len(selected) < args.batch_size:
            selected.append(allowed.pop(site) | dict(parks=options))
    extra = [r | dict(parks=spaced(r)) for r in allowed.values()]
    if len(selected) < args.batch_size:
        selected.extend(select_batch(extra, args.batch_size-len(selected), 8.))
    selected.sort(key=lambda row: row["parks"][0]["arc_m"])
    pins = {row["site"]: row["parks"] for row in selected}
    args.output.mkdir(parents=True, exist_ok=False)
    registration = args.output/"directional_queue.json"
    save(registration, dict(schema=SCHEMA, inputs=inputs, bias=bias, arrivals=arrivals,
                            sites=list(pins), prefer_without_plan=sorted(set(args.prefer)-pins.keys()),
                            selected=selected, original_fruit=book, scope="Planning only; not a successful pick."))
    rows = [r | dict(parks=pins[r["site"]]) if r["site"] in pins else r for r in cover["rows"]]
    save(args.output/"coverage.json", cover | dict(rows=rows, inputs=inputs | fingerprints([registration])))
    print(json.dumps(dict(arrival=bias, sites=list(pins), preferred=sorted(set(args.prefer)&pins.keys()))), flush=True)


def freeze(plan, reports, runs, out):
    spec, _ = collect.load_plan(plan, allow_unloading=True)
    _, observations, checked = past_evidence(runs)
    bias = arrival_sign(observations)
    arm, arm_inputs = arm_reports(reports)
    inputs = spec["inputs"] | checked | arm_inputs | fingerprints([plan, Path(__file__)])
    require_hashes(inputs)
    hints = hints_for(spec["legs"], arm, bias["perturbation"])
    if not hints:
        raise RuntimeError("No exact registered park passed the observed direction of arrival error")
    out.mkdir(parents=True, exist_ok=False)
    manifest = out/"teacher_hints.json"
    save(manifest, dict(schema=SCHEMA, inputs=inputs, arrivals=observations, bias=bias, hints=hints,
                        scope="Order only. No bypass of live IK, collision, contact or drop guards."))
    save(out/"capture_pass.json", spec | dict(inputs=inputs | fingerprints([manifest]), teacher_hints=str(manifest)))
    print(json.dumps(dict(arrival=bias, hinted_sites=list(hints))), flush=True)


def run(plan, wood, out, plugin):
    from agribot_hil_apple import harvest
    from .chain_oracle import NoPlan, frame_at_grasp

    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (collect.DOMAIN, "1"):
        raise RuntimeError("Run the teacher only in the private Gazebo domain")
    spec, _ = collect.load_plan(plan, allow_unloading=True)
    registered = Path(spec["teacher_hints"])
    decision = read(registered)
    if decision["schema"] != SCHEMA or any(spec["inputs"].get(k) != v for k, v in fingerprints([registered]).items()):
        raise ValueError("The search order is not sealed into this capture pass")
    require_hashes(decision["inputs"])
    original, approach = harvest.Harvester.candidates, harvest.approach_options

    def candidates(self, *args, **kwargs):
        site = self.task_manifest.get("paper_target_site")
        hint = decision["hints"].get(site)
        stops = self.task_manifest.get("pickup_stops", [])
        if not hint or len(stops) != 1 or stops[0]["park"] != hint["request"]:
            return original(self, *args, **kwargs)

        def order(target, shoulder, stem):
            try:
                yield from prioritize(approach, frame_at_grasp, hint["options"], target, shoulder, stem)
            except NoPlan:
                yield from approach(target, shoulder, stem)

        self.event("preflight_grasp_priority", site=site, angles=[r["angle"] for r in hint["options"]],
                   proof=str(registered), scope="Live checks unchanged")
        with patch.object(harvest, "approach_options", order):
            return original(self, *args, **kwargs)

    with patch.object(harvest.Harvester, "candidates", candidates):
        collect.run(plan, wood, out, simulation_tracking=True, allow_unloading=True,
                    review_parks=True, fixed_parking_plugin=plugin)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    children = cli.add_subparsers(dest="command", required=True)
    setup, define, live = children.add_parser("prepare"), children.add_parser("freeze"), children.add_parser("run")
    path = lambda value: Path(value).resolve()
    for command, options in ((setup, ("campaign", "coverage", "reference", "output")), (define, ("plan", "output")),
                             (live, ("plan", "wood", "output", "fixed-parking-plugin"))):
        for name in options:
            command.add_argument("--"+name, required=True, type=path)
    for cmd in (setup, define):
        cmd.add_argument("--arm", action="append", required=True, type=path)
        cmd.add_argument("--run", action="append", required=True, type=path)
    setup.add_argument("--prefer", action="append", default=[])
    setup.add_argument("--calibrate-run", action="append", type=path, default=[])
    setup.add_argument("--batch-size", type=int, default=8)
    setup.add_argument("--max-lane-gap", type=float, default=.35)
    a = cli.parse_args()
    if a.command == "prepare":
        if not (1 <= a.batch_size <= collect.MAX_BATCH_WITH_UNLOAD and .05 <= a.max_lane_gap <= .5):
            cli.error("Use bounded batch size and same-lane gap")
        prepare(a)
    elif a.command == "freeze":
        freeze(a.plan, a.arm, a.run, a.output)
    else:
        run(a.plan, a.wood, a.output, a.fixed_parking_plugin)
