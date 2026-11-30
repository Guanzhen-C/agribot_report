"""Capture a sealed non-default stem position without changing orchard geometry."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import full_orchard_collect as collect, full_orchard_teacher_hints as teacher
from .approach_capture import fingerprints, require_hashes
from .full_orchard_grouped_parks import station_key
from .joint_stations import read, save


DEPTH_SCHEMA = "stock-orchard-sealed-stem-position-v1"
DEFAULT_M = .020
INTERIOR_M = .005
STAGE_PASS = [1]*4


def inside_stem(depth, length):
    from agribot_hil_apple.fruit_geometry import stem_dimensions

    shape = stem_dimensions(length)
    lower = shape["collision_center"]-shape["collision_length"]/2
    upper = shape["collision_center"]+shape["collision_length"]/2
    return lower+INTERIOR_M <= depth <= upper-INTERIOR_M


def eligible_choices(checks, stem_m):
    selected = {}
    for row in checks:
        depth, angle, results = float(row["depth_m"]), tuple(map(float, row["angle"])), row["stages"]
        if (row["passed"] is not True or len(results) != 3 or
                [(x["base_index"], x["labels"]) for x in results] != list(enumerate([STAGE_PASS]*3)) or
                depth == DEFAULT_M or not inside_stem(depth, stem_m) or len(angle) != 2 or
                not all(map(math.isfinite, angle)) or abs(angle[0]) > math.pi or abs(angle[1]) >= math.pi/2):
            continue
        selected[(depth, angle)] = selected.get((depth, angle), 0)+1
    if not selected:
        return None
    by_depth = Counter()
    for (depth, _), count in selected.items():
        by_depth[depth] += count
    depth = min(by_depth, key=lambda p: (-by_depth[p], abs(p-DEFAULT_M)))
    angles = [angle for (p, angle), count in sorted(selected.items(), key=lambda r: -r[1]) if p == depth]
    return dict(depth_m=depth, stem_m=stem_m, angles=angles[:2], repetitions=by_depth[depth])


def bundle(geometry, assay, catalogue, fixed, output):
    ground, results, cat, route = map(read, (geometry, assay, catalogue, fixed))
    signed = ground["inputs"] | results["inputs"] | cat["fingerprints"] | route["inputs"] | fingerprints(
        [geometry, assay, catalogue, fixed, Path(__file__)])
    require_hashes(signed)
    if (str(geometry) not in results["inputs"] or len(route["waypoints"]) != 23 or
            Path(cat["source"]).resolve() != Path(route["source"]).resolve() or ground["bias"]["perturbation"] != 0):
        raise ValueError("The measured short-arrival pose, stem and all original orchard waypoints must match")
    locations = {r["site"]:r for r in cat["sites"]}
    original = {r["site"]:r for r in ground["rows"]}
    admissions = {}
    for row in results["results"]:
        site = row["site"]
        reference, target = original[site], locations[site]
        choices = eligible_choices(row["checks"], target["stem_m"])
        if choices is None:
            continue
        if target["tree"] != reference["tree"] or row["park"] not in reference["atlas_parks"] or site in admissions:
            raise ValueError("The certified fruit/park does not match the original inventory")
        admissions[site] = choices | dict(park=row["park"], tree=target["tree"], receipt=str(assay))
    if not admissions:
        raise ValueError("No common unchanged stem position has a complete checked chain")
    save(output, dict(schema=DEPTH_SCHEMA, source=route["source"], fixed_waypoints=route["waypoints"],
                      ready=admissions, side=0, inputs=signed,
                      scope="Native preflight only for the exact in-stem position, not a completed capture."))
    print(json.dumps(dict(sites=list(admissions), depths={s:p["depth_m"] for s,p in admissions.items()})), flush=True)


def checked_depths(plan, book, bias):
    if (book["schema"] != DEPTH_SCHEMA or book["fixed_waypoints"] != plan["fixed_waypoints"] or
            book["source"] != plan["source"] or book["side"] != bias):
        raise ValueError("The route or arrival side changed after the stem position was certified")
    result = {}
    for leg in plan["legs"]:
        if not (park := leg["harvest"]):
            continue
        for site in park["sites"]:
            row = book["ready"].get(site)
            if row is None or station_key(park) != station_key(row["park"]):
                continue
            if not inside_stem(row["depth_m"], row["stem_m"]):
                raise ValueError("The signed grasp point is outside the original stem interior")
            result[site] = row
    return result


def freeze(plan, reports, runs, depth_book, out):
    spec, _ = collect.load_plan(plan, allow_unloading=True)
    _, observations, checked = teacher.past_evidence(runs)
    bias = teacher.arrival_sign(observations)
    arm, legacy = teacher.arm_reports(reports)
    book = read(depth_book)
    inputs = spec["inputs"] | checked | legacy | book["inputs"] | fingerprints([plan, depth_book, Path(__file__)])
    require_hashes(inputs)
    depth = checked_depths(spec, book, bias["perturbation"])
    hints = teacher.hints_for(spec["legs"], arm, bias["perturbation"])
    for site, row in depth.items():
        hints[site] = dict(request=row["park"]["pose"], options=[dict(angle=a, checked_base=row["park"]["models"][0])
                                                          for a in row["angles"]])
    requested = {site for leg in spec["legs"] if leg["harvest"] for site in leg["harvest"]["sites"]}
    if requested != hints.keys():
        raise ValueError("Every admitted fruit needs a native, exact-park approach proof")
    out.mkdir(parents=True, exist_ok=False)
    manifest = out/"teacher_hints.json"
    save(manifest, dict(schema=teacher.SCHEMA, inputs=inputs, arrivals=observations, bias=bias,
                        hints=hints, depths=depth, book=str(depth_book),
                        scope="Only checked approach order and certified interior stem position are nominated."))
    save(out/"capture_pass.json", spec | dict(inputs=inputs | fingerprints([manifest]), teacher_hints=str(manifest)))


def adjusted_observation(observation, model, row):
    fruits = observation["fruits"]
    selected = [f for f in fruits if f["model"] == model]
    if len(selected) != 1:
        raise RuntimeError("The exact original stem is not present exactly once")
    fruit, = selected
    length, depth = float(fruit["socket_to_branch_m"]), row["depth_m"]
    grasp, stem = np.asarray(fruit["grasp_in_base"]), np.asarray(fruit["stem_axis_in_base"])
    if (not math.isclose(length, row["stem_m"], abs_tol=.00001, rel_tol=0.) or not inside_stem(depth, length) or
            grasp.shape != (3,) or stem.shape != (3,) or not np.isfinite([grasp, stem]).all() or
            not math.isclose(float(np.linalg.norm(stem)), 1., abs_tol=.001)):
        raise RuntimeError("Live stem geometry does not match its registered interior grasp")
    shifted = (grasp+(depth-DEFAULT_M)*stem).tolist()
    return observation | dict(fruits=[f | dict(grasp_in_base=shifted) if f is fruit else f for f in fruits])


def run(plan, wood, out, plugin):
    from agribot_hil_apple import harvest

    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (collect.DOMAIN, "1"):
        raise RuntimeError("Use the private Gazebo domain for a non-default harvest point")
    spec, _ = collect.load_plan(plan, allow_unloading=True)
    hint_file = Path(spec["teacher_hints"])
    hints = read(hint_file)
    require_hashes(spec["inputs"] | hints["inputs"])
    book = Path(hints["book"])
    if (any(spec["inputs"].get(k) != v for k,v in fingerprints([hint_file, book]).items()) or
            checked_depths(spec, read(book), hints["bias"]["perturbation"]) != hints["depths"]):
        raise ValueError("Unsealed change to the per-fruit virtual motion target")
    original = harvest.Harvester.candidates
    depths = hints["depths"]

    def candidates(arm, models=None, maximum=None):
        site = arm.task_manifest.get("paper_target_site")
        row = depths.get(site)
        if row is None:
            return original(arm, models=models, maximum=maximum)
        stops = arm.task_manifest.get("pickup_stops", [])
        if (len(stops) != 1 or stops[0]["park"] != row["park"]["pose"] or
                models is None or set(stops[0]["target_models"]) != set(models) or len(models) != 1):
            raise RuntimeError("The live selected fruit or stop differs from the depth proof")
        model, = models
        wait = arm.wait_observation

        def measure():
            return adjusted_observation(wait(), model, row)

        arm.event("paper_stem_position_nominated", site=site, model=model, grasp_from_socket_m=row["depth_m"],
                  proof=str(book), scope="Planning candidate only; fresh collision, contact and custody unchanged")
        # Only the candidate builder sees the shifted target; camera observations and the world do not change.
        with patch.object(arm, "wait_observation", measure):
            return original(arm, models=models, maximum=maximum)

    with patch.object(harvest.Harvester, "candidates", candidates):
        teacher.run(plan, wood, out, plugin)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    seal, prep, live = [sub.add_parser(cmd) for cmd in ("bundle", "freeze", "run")]
    path = lambda v: Path(v).resolve()
    for p, fields in ((seal, ("geometry", "assay", "catalogue", "fixed", "output")),
                      (prep, ("plan", "depth-book", "output")), (live, ("plan", "wood", "output", "fixed-parking-plugin"))):
        for name in fields:
            p.add_argument("--"+name, type=path, required=True)
    prep.add_argument("--arm", type=path, action="append", default=[])
    prep.add_argument("--run", type=path, action="append", required=True)
    a = cli.parse_args()
    if a.mode == "bundle":
        bundle(a.geometry, a.assay, a.catalogue, a.fixed, a.output)
    elif a.mode == "freeze":
        freeze(a.plan, a.arm, a.run, a.depth_book, a.output)
    else:
        run(a.plan, a.wood, a.output, a.fixed_parking_plugin)
