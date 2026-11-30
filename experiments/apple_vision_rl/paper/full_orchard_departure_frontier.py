"""Qualify the remaining arm-positive fruit for sequential original-route collection."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
from itertools import product
import json
import math
import os
from pathlib import Path

from scipy.spatial.transform import Rotation
import yaml

from . import full_orchard_teacher_hints as teacher
from .approach_capture import fingerprints, require_hashes
from .full_orchard_aligned_plan import add_lead_in, terminal_alignment
from .full_orchard_arm_preflight import SCHEMA as ARM
from .full_orchard_axial_capture import DEFAULT_M, DEPTH_SCHEMA, checked_depths, inside_stem
from .full_orchard_batch_queue import SCHEMA
from .full_orchard_collect import UNLOAD_MODE, check_rejoin, load_plan, ordered_passages, read_trace
from .full_orchard_grouped_parks import passing_perturbations, station_key
from .full_orchard_hybrid_queue import SPACING_M
from .full_orchard_pass_queue import path_check
from .full_orchard_rejoin_plan import measured_rejoins, start_clear
from .full_orchard_rolling_campaign import FAILURES, same_park
from .full_orchard_route import ordered_legs
from .full_orchard_selective_ingress import LENGTHS_M
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid, blocked_segment
from .orchard_smac_preflight import DOMAIN, planner


def planar(base):
    if len(base) != 7 or not all(map(math.isfinite, base)) or not .99 <= math.hypot(*base[3:]) <= 1.01:
        raise ValueError("Need a valid measured or forecast base pose")
    return [*base[:2], float(Rotation.from_quat(base[3:]).as_euler("xyz")[2])]


def body_shift(before, after):
    x, y, yaw = before
    dx, dy = after[0]-x, after[1]-y
    c, s = math.cos(yaw), math.sin(yaw)
    return [c*dx+s*dy, -s*dx+c*dy, math.remainder(after[2]-yaw, math.tau)]


def shifted(pose, shift):
    x, y, yaw = pose
    u, v, delta = shift
    c, s = math.cos(yaw), math.sin(yaw)
    return [x+c*u-s*v, y+s*u+c*v, math.remainder(yaw+delta, math.tau)]


def departure_starts(park, bases, drift):
    supported = [planar(base) for base in bases]
    # Try the observed nonzero perturbations before querying the nominal starts.
    starts = [shifted(pose, offset) for pose in supported for offset in drift]
    return list(dict.fromkeys(tuple(p) for p in [*starts, *supported, park["pose"]]))


def swept_prefix(path, fields, footprint, minimum=3.):
    clip, length = [path[0]], 0.
    for point in path[1:]:
        length += math.dist(clip[-1][:2], point[:2])
        clip.append(point)
        if length >= minimum:
            break
    blocked = [blocked_segment(field, clip, footprint) for field in fields]
    return dict(length_m=length, blocked=blocked, accepted=length >= minimum and not any(p is not None for p in blocked))


def native_leg(query, starts, goals, fields, footprint, parking=None, guide=None, departure=False):
    checks = []
    for start in starts:
        path, status, wall = query(start, goals)
        native = path_check(path, status, goals)
        test = dict(start=start, status=status, native=native, elapsed_s=wall)
        review = []
        if native["accepted"]:
            if departure:
                test["head"] = swept_prefix(path, fields, footprint)
                review.append(test["head"]["accepted"])
            if guide is not None:
                test["guide"] = [start_clear(path, guide, field, footprint) for field in fields]
                review.extend(part["accepted"] for part in test["guide"])
            if parking is not None:
                test["lead"] = [terminal_alignment(path, parking, field, footprint) for field in fields]
                review.extend(part["accepted"] for part in test["lead"])
        test["accepted"] = native["accepted"] and all(review)
        checks.append(test)
        if not test["accepted"]:
            return False, checks
    return True, checks


def guide_candidates(park, span, trace, fields, footprint):
    # Short forward samples catch usable lane guides a reference logger may miss.
    options = [[*item["pose"]] for item in measured_rejoins(park, trace, fields[0], footprint, span, limit=10)]
    for forward, lateral in product((1.45, 1.8, 2.3, 3.0), (0., .13, -.13, .31, -.31)):
        options.append(shifted(park, [forward, lateral, 0.]))
    for pose in options:
        try:
            check_rejoin(park, pose, fields[0], footprint)
        except ValueError:
            continue
        if math.dist(pose[:2], park[:2]) <= span and fields[1].covers_footprint(pose, footprint):
            yield pose


def materialize(anchors, candidates, grid, footprint):
    selected = sorted(candidates, key=lambda option: option["park"]["arc_m"])
    raw = ordered_legs(anchors, [p["park"] | dict(sites=[p["site"]]) for p in selected])
    legs, guide = [], None
    for index, leg in enumerate(raw):
        if leg["harvest"]:
            leg = add_lead_in(leg, selected[index]["lead_m"], grid, footprint)
            request = selected[index]["guide"]
            if request is not None:
                leg["harvest"]["rejoin"] = request
        if guide is not None:
            leg["goals"].insert(0, guide)
        guide = leg["harvest"].get("rejoin") if leg["harvest"] else None
        legs.append(leg)
    return legs, selected


def prequalify(query, route, anchors, option, trace, fields, footprint, guides, drift):
    park = option["park"]
    position = park["pose"]
    if park["arc_m"] >= anchors[-1]["arc_m"]:
        return None, dict(reason="after_final_waypoint")
    entry, exit_leg = ordered_legs(anchors, [park | dict(sites=[option["site"]])])
    ingress = []
    for length in LENGTHS_M:
        try:
            led = add_lead_in(entry, length, fields[0], footprint)
        except ValueError as error:
            ingress.append(dict(length_m=length, rejected=str(error)))
            continue
        if blocked_segment(fields[1], [led["harvest"]["lead_in"], position], footprint) is not None:
            ingress.append(dict(length_m=length, rejected="low_wood_ingress"))
            continue
        passed, tested = native_leg(query, [route["pose"]], led["goals"], fields, footprint, parking=position)
        ingress.append(dict(length_m=length, tests=tested))
        if passed:
            break
    else:
        return None, dict(reason="ingress_not_qualified", ingress=ingress)
    span = anchors[exit_leg["passes"][0]-1]["arc_m"] - park["arc_m"] - .15
    direct = exit_leg["goals"]
    starts = departure_starts(park, option["bases"], drift)
    passed, checked = native_leg(query, starts, direct, fields, footprint, departure=True)
    receipt = dict(ingress=ingress, departure=[dict(guide=None, tests=checked)])
    if passed:
        return option | dict(lead_m=length, starts=starts, guide=None), receipt
    tried = {tuple(checked[-1]["start"])}
    for guide in guide_candidates(position, span, trace, fields, footprint):
        if len(receipt["departure"]) > guides:
            break
        order = sorted(starts, key=lambda start: start not in tried)
        passed, checked = native_leg(query, order, [guide, *direct], fields, footprint, guide=guide, departure=True)
        receipt["departure"].append(dict(guide=guide, tests=checked))
        if passed:
            return option | dict(lead_m=length, starts=starts, guide=guide), receipt
        tried.add(tuple(checked[-1]["start"]))
    return None, receipt | dict(reason="departure_not_qualified")


def recorded_options(index, route, history, reserved, sources):
    queue = []
    rejected = []
    cache = {}

    def source(name):
        path = Path(name)
        if name not in cache:
            signed = fingerprints([path])
            if signed.get(name) != index["inputs"].get(name) or name not in index["inputs"]:
                raise ValueError("The original native receipt is not pinned in the stock inventory")
            report = read(path)
            sources.update(signed | report["inputs"])
            cache[name] = report
        return cache[name]

    for row in index["rows"]:
        site, tree = row["site"], row["tree"]
        if row["state"] != "native_chain_only" or site in reserved:
            continue
        visits = history.get(site, [])
        if any(r["status"] == "captured_full_route" for r in visits):
            continue
        failed = [r["park"]["pose"] for r in visits if r["status"] in FAILURES]
        options = {}
        for checked in row["standard_arm"]:
            if not checked["side_checked"]:
                continue
            proof = source(checked["receipt"])
            case, = [r for r in proof["results"] if r["site"] == site and r["tree"] == tree]
            if proof["schema"] != ARM:
                raise ValueError("A standard-angle candidate needs a native arm receipt")
            for result in case["passing"]:
                park = result["park"]
                if park["pose"] not in checked["side_checked"] or 0 not in passing_perturbations(result):
                    continue
                angle = result["angle"]
                if not valid_angle(angle) or park.get("depth_m", DEFAULT_M) != DEFAULT_M:
                    raise ValueError("The proposed default stem grasp differs from its native arm receipt")
                key = (station_key(park), DEFAULT_M)
                bases = park["models"][:3] if park.get("models") else [result["estimated_base"], result["perturbations"][0]["base"]]
                option = options.setdefault(key, dict(site=site, tree=tree, park=park, bases=bases, hints=[], depth=None))
                hint = dict(angle=angle, checked_base=result["estimated_base"])
                if hint not in option["hints"] and len(option["hints"]) < 2:
                    option["hints"].append(hint)
        for checked in row["axial_arm"]:
            book = source(checked["receipt"])
            depth = book["ready"][site]
            park = depth["park"]
            if (book["schema"] != DEPTH_SCHEMA or book["side"] != 0 or book["source"] != route["source"] or
                    book["fixed_waypoints"] != route["waypoints"] or depth["tree"] != tree or
                    not inside_stem(depth["depth_m"], depth["stem_m"]) or len(park["models"]) < 3 or
                    not depth["angles"] or not all(map(valid_angle, depth["angles"]))):
                raise ValueError("The sealed same-stem target differs from the route or fruit")
            options.setdefault((station_key(park), depth["depth_m"]), dict(site=site, tree=tree, park=park,
                bases=park["models"][:3], hints=[dict(angle=a, checked_base=park["models"][0]) for a in depth["angles"]], depth=depth))
        for option in options.values():
            if any(same_park(option["park"]["pose"], prev) for prev in failed):
                rejected.append(dict(site=site, pose=option["park"]["pose"], reason="previous_live_refusal_at_this_park"))
            else:
                queue.append(option)
        if not options:
            rejected.append(dict(site=site, reason="no_native_chain_for_witnessed_arrival_side"))
    return queue, rejected


def valid_angle(angle):
    return (len(angle) == 2 and all(map(math.isfinite, angle)) and
            abs(angle[0]) <= math.pi and abs(angle[1]) < math.pi/2)


def pack(options, slots, check):
    groups, deferred = [], []
    for option in options:
        for group in groups:
            if len(group) >= slots or any(other["tree"] == option["tree"] or
                    abs(other["park"]["arc_m"]-option["park"]["arc_m"]) < SPACING_M for other in group):
                continue
            if check([*group, option]):
                group.append(option)
                break
        else:
            if check([option]):
                groups.append([option])
            else:
                deferred.append(option)
    return groups, deferred


def finish_plan(out, legs, group, route, bias, inputs):
    out.mkdir()
    depths = {p["site"]: p["depth"] for p in group if p["depth"] is not None}
    book = out/"stem_book.json"
    save(book, dict(schema=DEPTH_SCHEMA, source=route["source"], fixed_waypoints=route["waypoints"], side=0,
                    ready=depths, inputs=inputs, scope="Unchanged stock stems and previous native chain proofs."))
    bound = inputs | fingerprints([book])
    spec = dict(schema=SCHEMA, source=route["source"], full_map=route["map"], start=route["pose"],
                fixed_waypoints=route["waypoints"], pass_order=list(range(1, 24)), legs=legs,
                local_only=True, unload_mode=UNLOAD_MODE, inputs=bound, scope="Preflight only, not a completed harvest.")
    if checked_depths(spec, read(book), bias["perturbation"]) != depths:
        raise ValueError("A staged stop changed the sealed native arm park")
    hints = out/"teacher_hints.json"
    save(hints, dict(schema=teacher.SCHEMA, book=str(book), bias=bias, inputs=bound, depths=depths,
                     hints={p["site"]: dict(request=p["park"]["pose"], options=p["hints"]) for p in group},
                     scope="Only native angle order; mandatory live arm, contact and cargo gates still unchanged."))
    file = out/"capture_pass.json"
    save(file, spec | dict(inputs=bound | fingerprints([hints]), teacher_hints=str(hints)))
    load_plan(file, allow_unloading=True)
    return file


def run(a):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (DOMAIN, "1"):
        raise RuntimeError("Only the local planning domain may screen candidates")
    fixed, original = (a.campaign/name for name in ("fixed_route.json", "route_fruit_inventory.json"))
    route, stock, index, snapshot, drift = map(read, (fixed, original, a.inventory, a.snapshot, a.drift))
    ids = {r["site"]: r["tree"] for r in stock["rows"]}
    if ({r["site"]: r["tree"] for r in index["rows"]} != ids or len(ids) != len(stock["rows"]) or
            [r["pose"] for r in stock["anchors"]] != route["waypoints"] or len(route["waypoints"]) != 23):
        raise ValueError("Keep the entire stock orchard and every original required point")
    runs = [Path(r) for r in snapshot["runs"]]
    calibration = [p for p in runs if (p/"verified_collection.json").is_file()]
    visits, arrivals, pins = teacher.past_evidence(runs, calibration)
    bias = teacher.arrival_sign(arrivals)
    if bias["perturbation"] != 0:
        raise ValueError("The signed arm proofs use the observed short-arrival side")
    previous = {}
    for result in visits:
        previous.setdefault(result["site"], []).append(result)
    reserved = set()
    for file in a.reserve:
        spec, sites = load_plan(file, allow_unloading=True)
        pins |= spec["inputs"] | fingerprints([file])
        reserved.update(sites)
    candidates, deferred = recorded_options(index, route, previous, reserved, pins)
    grid = Grid.read(Path(route["map"])); wood = read(a.wood)
    projected, *_ = grid.collision_projection(wood["vertices_in_world"], wood["triangles"], WOOD_BAND)
    fields = grid, replace(grid, pixels=projected)
    proof, truth = a.reference/"verified_collection.json", a.reference/"nav_truth.jsonl"
    known, trace = read(proof), read_trace(truth)
    if not known["full_route"] or len(ordered_passages(trace, route["waypoints"])) != 23:
        raise ValueError("Departure guides need an actual completed full-route reference")
    grasp_bases = {d["base"]: d["pose"] for d in drift["rows"]}
    offsets = [body_shift(grasp_bases["before_pick"], grasp_bases[k]) for k in ("after_pick", "failed_plan_start")]
    nav, config = Path(route["source"])/"rdk/nav2.yaml", a.campaign/"nav2_planning.yaml"
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    pins |= route["inputs"] | stock["inputs"] | index["inputs"] | snapshot["inputs"] | known["inputs"] | drift["inputs"]
    pins |= fingerprints([Path(__file__), fixed, original, a.inventory, a.snapshot, a.drift, a.wood,
                          proof, truth, nav, config, grid.path, grid.image_path])
    require_hashes(pins)
    a.output.mkdir(parents=True, exist_ok=False)
    register = a.output/"registration.json"
    save(register, dict(inputs=pins, stock=len(ids), reserved=sorted(reserved), bias=bias, drift_samples=offsets,
                        candidates=candidates, deferred=deferred, scope="Prior native chains, pending physical drives."))
    reports, ready, whole = [], {}, []
    anchors = stock["anchors"]
    with contextmanager(planner)(grid, config, route["pose"], a.output) as query:
        for option in candidates:
            qualified, report = prequalify(query, route, anchors, option, trace, fields, footprint, a.guides, offsets)
            reports.append(dict(site=option["site"], park=option["park"]["pose"], accepted=qualified is not None, **report))
            if qualified:
                old = ready.get(option["site"])
                if old is None or (old["guide"] is not None and qualified["guide"] is None):
                    ready[option["site"]] = qualified
            print(json.dumps(dict(checked=len(reports), candidates=len(candidates), site=option["site"],
                                  accepted=qualified is not None, ready_sites=len(ready))), flush=True)
        screens = a.output/"single_stop_screens.json"
        save(screens, dict(inputs=fingerprints([register]), reports=reports, admitted=list(ready)))
        cached, batches = {}, {}

        def group_check(options):
            legs, selected = materialize(anchors, options, grid, footprint)
            starts, prior = [route["pose"]], None
            ident = tuple(p["site"] for p in selected)
            output = []
            for i, leg in enumerate(legs):
                park = leg["harvest"]
                guide = prior["guide"] if prior else None
                key = tuple(map(tuple, starts)), tuple(map(tuple, leg["goals"])), guide is not None, park is not None
                if key not in cached:
                    cached[key] = native_leg(query, starts, leg["goals"], fields, footprint,
                                              parking=park["pose"] if park else None, guide=guide, departure=prior is not None)
                confirmed, checked = cached[key]
                output.append(dict(leg=i+1, accepted=confirmed, checks=checked))
                if not confirmed:
                    whole.append(dict(sites=ident, accepted=False, legs=output))
                    return False
                if park:
                    prior = selected[i]
                    starts = prior["starts"]
            whole.append(dict(sites=ident, accepted=True, legs=output))
            batches[ident] = legs
            return True

        ordered = sorted(ready.values(), key=lambda p: (p["guide"] is not None, p["park"]["arc_m"]))
        groups, ungrouped = pack(ordered, a.batch, group_check)
    assembly = a.output/"whole_route_screens.json"
    save(assembly, dict(inputs=pins | fingerprints([register, screens]), trials=whole, deferred=[r["site"] for r in ungrouped]))
    bound = pins | fingerprints([register, screens, assembly])
    require_hashes(bound)
    next_runs = []
    for i, group in enumerate(groups, 1):
        group.sort(key=lambda p: p["park"]["arc_m"])
        names = tuple(p["site"] for p in group)
        selected = finish_plan(a.output/f"pass_{i:03d}", batches[names], group, route, bias, bound)
        next_runs.append(dict(sites=names, plan=str(selected), inputs=fingerprints([selected])))
    save(a.output/"frontier.json", dict(inputs=bound, sites_screened=len({x["site"] for x in reports}),
         parks_screened=len(reports), passes=next_runs, scope="No planning result counts toward the full-route data set."))
    print(json.dumps(dict(parks=len(reports), single_stops=len(ready), passes=[p["sites"] for p in next_runs])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign", "inventory", "snapshot", "reference", "drift", "wood", "output"):
        parser.add_argument("--"+name, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--reserve", action="append", type=lambda s: Path(s).resolve(), default=[])
    parser.add_argument("--batch", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--guides", type=int, choices=range(1, 31), default=18)
    run(parser.parse_args())
