"""Search all remaining original fruit with real grasp templates from other trees."""

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import replace
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_axial_capture import DEFAULT_M, STAGE_PASS, eligible_choices, inside_stem
from .full_orchard_campaign import isolated_command
from .full_orchard_clearance_retarget import ANCHOR_MARGIN_M, MAX_ROUTE_OFFSET_M, compensated_request, identity
from .full_orchard_collect import ordered_passages, read_trace
from .full_orchard_departure_frontier import finish_plan, materialize, prequalify, shifted
from .full_orchard_ground_parks import SCHEMA, admissible, predicted_states
from .full_orchard_grouped_parks import round_interleave
from .full_orchard_guarded_frontier import inspect_receipt
from .full_orchard_rolling_campaign import FAILURES, same_park
from .full_orchard_teacher_hints import past_evidence
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid
from .orchard_smac_preflight import DOMAIN, planner
from .orchard_tool_clearance import approach_frames, reference_guesses
from .park_reach_search import wheel_offset
from .terrain_replay import registered_mesh


DONOR_BUDGET = 24
BLOCKED_TREES = {22, 214, 237, 318}
JITTERS = ((0., 0., 0.), (.08, 0., 0.), (-.08, 0., 0.), (0., .075, 0.), (0., -.075, 0.),
           (0., 0., .11), (0., 0., -.11))


def radial(row, trees):
    dx, dy = np.asarray(row["socket_pose"][:2])-np.asarray(trees[row["tree"]]["tree_center"])
    length = math.hypot(dx, dy)
    return None if length < .036 else (math.atan2(dy, dx), length)


def transport(body, socket, destination, rotation, ray):
    around = Rotation.from_euler("z", rotation)
    moved = np.asarray(destination[:3])+around.apply(np.asarray(body[:3])-socket[:3])
    frame = around*Rotation.from_quat(body[3:])
    return np.r_[moved, frame.as_quat()], around.apply(ray)


class DirectedRoute:
    def __init__(self, samples, stops):
        samples, stops = np.asarray(samples), np.asarray(stops)
        gap = np.min(np.abs(samples[:,0,None]-stops), axis=1)
        self.samples = samples[(gap >= ANCHOR_MARGIN_M) & (samples[:,0] >= ANCHOR_MARGIN_M) & (samples[:,0] < stops[-1])]
        self.tree = cKDTree(self.samples[:,1:3])

    def project(self, pose):
        ids = self.tree.query_ball_point(pose[:2], MAX_ROUTE_OFFSET_M)
        nearby = [(math.dist(pose[:2], row[1:3]), float(row[0])) for row in self.samples[ids]
                  if abs(math.remainder(row[3]-pose[2], math.tau)) <= .38]
        if nearby:
            offset, arc = min(nearby)
            return arc, offset
        return None


def templates(reference, locations, trees, pivot):
    refs, pins = reference_guesses(reference, locations, pivot)
    retrieved = {}
    for case in refs:
        source = locations[case["site"]]
        polar = radial(source, trees)
        if polar is None or source["tree"] in BLOCKED_TREES:
            continue
        angle, radius = polar
        accepted = read(Path(case["reference"]))
        choice = case["choice"]
        _, _, rays, _ = approach_frames(source["socket_pose"], [choice])
        body = np.asarray(accepted["actual_base_in_world"])
        key = (source["site"], *np.round(body, 3), *np.round(choice, 3))
        retrieved[key] = dict(site=source["site"], tree=source["tree"], radial_yaw=angle,
          radius=radius, socket=source["socket_pose"], body=body, depth=choice[0], ray=rays[0], witness=case["reference"])
    if len({r["tree"] for r in retrieved.values()}) < 3:
        raise ValueError("Require genuine physically recorded templates from multiple original trees")
    return list(retrieved.values()), pins


def nominations(target, polar, donors, lane, residual, refused):
    angle, radius = polar
    socket = target["socket_pose"]
    similarity = lambda donor: abs(donor["radius"]-radius)+1.6*abs(donor["socket"][2]-socket[2])
    choices, used = {}, set()
    for src in sorted((r for r in donors if r["tree"] != target["tree"]), key=similarity):
        if src["tree"] in used:
            continue
        used.add(src["tree"])
        depth = src["depth"] if inside_stem(src["depth"], target["stem_m"]) else DEFAULT_M
        if inside_stem(depth, target["stem_m"]):
            translated, ray = transport(src["body"], src["socket"], socket, angle-src["radial_yaw"], src["ray"])
            center = compensated_request(translated, residual)
            for spice in JITTERS:
                place = shifted(center, spice)
                at = lane.project(place)
                if at is None or any(same_park(place, unsafe) for unsafe in refused):
                    continue
                score = similarity(src)+.13*at[1]+math.hypot(*spice[:2])+.23*abs(spice[2])
                key = (*identity(place), depth)
                if key not in choices or choices[key][0] > score:
                    choices[key] = (score, place, at, translated, depth, ray, src)
        if len(used) >= DONOR_BUDGET:
            break
    return sorted(choices.values(), key=lambda q:q[0])


def run(a):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (DOMAIN, "1"):
        raise RuntimeError("Use the local research planner, not the HIL or physical ROS network")
    fixed, inventory, coverage, config = (a.campaign/n for n in
        ("fixed_route.json", "route_fruit_inventory.json", "aisle_fruit_coverage.json", "nav2_planning.yaml"))
    route, inv, cover, cat, cal, drift = map(read, (fixed,inventory,coverage,a.catalogue,a.terrain,a.drift))
    trees = read(a.trees)["trees"]
    prior, ledger, data, accepted = inspect_receipt(a.snapshot)
    location = {r["site"]:r for r in cat["sites"]}
    ident = lambda rows:{r["site"]:(r["tree"],r["socket_pose"]) for r in rows}
    if (len(location) != 1016 or location.keys() != data["sites"].keys() or
            ident(location.values()) != ident(inv["rows"]) or ident(inv["rows"]) != ident(cover["rows"]) or
            route["source"] != cat["source"] or len(route["waypoints"]) != 23 or cal["schema"] != SCHEMA or
            [r["pose"] for r in inv["anchors"]] != route["waypoints"] or drift["bias"]["perturbation"] != 0):
        raise ValueError("Require all 1,016 original fruit in the unmodified 23-waypoint orchard")
    for item in location.values():
        anchors = trees[item["tree"]]["anchors"]
        if item["site"].startswith("background_") and min(math.dist(item["branch_anchor"], r) for r in anchors) > 1.e-5:
            raise ValueError("The putative trunk does not own the recorded apple anchor")
    complete = {site for site,_ in accepted.values()}
    history, _, old = past_evidence(list(map(Path,prior["runs"])), [])
    refused = defaultdict(list)
    for row in history:
        if row["status"] in FAILURES:
            refused[row["site"]].append(row["park"]["pose"])
    source = Path(route["source"])
    world, vehicle, nav = (source/p for p in ("world.sdf","vehicle.sdf","rdk/nav2.yaml"))
    floor, terrain, wheels = registered_mesh(world, vehicle)
    clearance = wheel_offset(vehicle)
    grid, wood = Grid.read(Path(route["map"])), Path(cat["wood_cache"])
    forest = read(wood)
    low = replace(grid,pixels=grid.collision_projection(forest["vertices_in_world"],forest["triangles"],WOOD_BAND)[0])
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    trace_file, drive_proof = a.reference/"nav_truth.jsonl", a.reference/"verified_collection.json"
    trace, drive = read_trace(trace_file), read(drive_proof)
    if drive["full_route"] is not True or len(ordered_passages(trace, route["waypoints"])) != 23:
        raise ValueError("Do not transfer a candidate onto an unobserved drive")
    pivot = np.asarray(cover["pivot_in_base"])
    reach = cover["distal_length_m"]+cover["allowance_m"]
    stats = {}
    donors, donor_pins = templates(a.snapshot, location, trees, pivot)
    pins = prior["inputs"] | cat["fingerprints"] | old | donor_pins | fingerprints([
        Path(__file__),a.snapshot,ledger,a.terrain,a.trees,a.drift,a.catalogue,fixed,inventory,coverage,config,wood,
        trace_file,drive_proof,world,vehicle,nav,floor,grid.path,grid.image_path])
    for row in (route, inv, cover, cal, drift, drive):
        pins |= row["inputs"]
    require_hashes(pins)
    a.output.mkdir(parents=True, exist_ok=False)
    median, peak = np.asarray(cal["median"]), np.asarray(cal["heldout_peak"])
    arcs = [r["arc_m"] for r in inv["anchors"]]
    lane = DirectedRoute(inv["samples"], arcs)
    sectors = defaultdict(list)
    for site, target in location.items():
        state = stats[site] = dict(tree=target["tree"], status="unresolved")
        polar = radial(target, trees)
        if site in complete or polar is None:
            state["status"] = "already_physically_verified" if site in complete else "no_clear_trunk_radial_frame"
            continue
        options = nominations(target, polar, donors, lane, median, refused[site])
        found = []
        tests = Counter()
        stem_axis = Rotation.from_euler("xyz", target["socket_pose"][3:]).apply([0.,0.,1.])
        for cost, place, match, aimed, depth, ray, src in options:
            tests["stops_looked_at"] += 1
            if any(math.dist(place[:2], q["pose"][:2]) < .045 and
                   abs(math.remainder(place[2]-q["pose"][2], math.tau)) < .06 for q in found):
                continue
            try:
                nom, estimate, pair = predicted_states(terrain, wheels, clearance, place, median)
            except ValueError:
                tests["no_ground_support"] += 1
                continue
            bases = [nom, estimate, *pair]
            grasp = np.asarray(target["socket_pose"][:3])+depth*stem_axis
            if admissible(place, bases[:3], pivot, grasp, reach, peak, grid, low, footprint) is None:
                tests["footprint_or_reach_veto"] += 1
                continue
            found.append(dict(pose=place, arc_m=match[0], route_offset_m=match[1], models=bases, depth_m=depth,
                direction_world=ray.tolist(), rank_cost=float(cost+abs(aimed[2]-estimate[2])), donor=src["site"],
                donor_receipt=src["witness"]))
            if len(found) == a.parks_per_fruit:
                break
        state.update(status="native_arm_pending" if found else "no_qualified_pose_in_this_search",
                     transferred_options=len(options), static_checks=tests, native_candidates=len(found))
        if found:
            sectors[int(found[0]["arc_m"]//40.)].append(dict(site=site,tree=target["tree"],atlas_parks=found))
    for rows in sectors.values():
        rows.sort(key=lambda row:(row["atlas_parks"][0]["rank_cost"],row["site"]))
    offers = list(round_interleave(sectors))
    census = a.output/"original_roster_cross_tree_stages.json"
    save(census, dict(status=stats, inputs=pins, counts=Counter(p["status"] for p in stats.values()),
        scope="Every original identity accounted for, but finite pose failures do not prove inaccessibility."))
    geometry = a.output/"native_candidates.json"
    save(geometry, dict(schema=SCHEMA, bias=drift["bias"], inputs=pins|fingerprints([census]),
        rows=offers, sites=[r["site"] for r in offers], scope="Cross-tree templates are only new nominations."))
    print(json.dumps(dict(census=len(stats), prior_complete=len(complete), donor_grasps=len(donors),
         native_fruit=len(offers), native_park_proposals=sum(len(r["atlas_parks"]) for r in offers))), flush=True)
    if not offers:
        return
    isolated_command("full_orchard_tool_parks", 98, ["arm", "--geometry", geometry, "--catalogue", a.catalogue,
        "--output", a.output/"native", "--limit", len(offers)]).check_returncode()
    native = a.output/"native/evidence.json"
    checked = read(native)
    offered = {r["site"]:r for r in offers}
    if {r["site"] for r in checked["results"]} != offered.keys():
        raise ValueError("Native assay did not account for every nominated original fruit")
    pins |= checked["inputs"] | fingerprints([geometry,native])
    require_hashes(pins)
    reports, qualified = [], []
    with contextmanager(planner)(grid,config,route["pose"],a.output) as query:
        for r in checked["results"]:
            site, park = r["site"], r["park"]
            if park not in offered[site]["atlas_parks"]:
                raise ValueError("Native arm check changed the stock parking candidate")
            match = [x for x in r["checks"] if x["passed"] and len(x["stages"]) == 3 and
                     all(z["labels"] == STAGE_PASS for z in x["stages"])]
            if not match:
                reports.append(dict(site=site, state="native_arm_not_qualified"))
                continue
            hit = match[0]
            case = dict(site=site,tree=location[site]["tree"],park=park,bases=park["models"][:3],depth=None,
                        hints=[dict(angle=hit["angle"],checked_base=park["models"][0])])
            if hit["depth_m"] != DEFAULT_M:
                proof = eligible_choices(r["checks"], location[site]["stem_m"])
                if proof is None:
                    raise ValueError("The exact nonstandard original stem depth wasn't checked")
                case["depth"] = proof | dict(tree=case["tree"],park=park,receipt=str(native))
            accepted, details = prequalify(query,route,inv["anchors"],case,trace,(grid,low),footprint,8,drift["drift_samples"])
            reports.append(dict(site=site,donor=park["donor"],state="native_both_qualified" if accepted else
                                "native_route_not_qualified",details=details))
            print(json.dumps(dict(site=site,both=accepted is not None,donor=park["donor"])),flush=True)
            if accepted is not None:
                qualified.append(accepted)
    report = a.output/"route_checks.json"
    save(report,dict(inputs=pins,checks=reports,counts=Counter(r["state"] for r in reports)))
    pins |= fingerprints([report])
    passes = []
    for item in qualified:
        legs, group = materialize(inv["anchors"],[item],grid,footprint)
        path = finish_plan(a.output/item["site"],legs,group,route,drift["bias"],pins)
        passes.append(dict(sites=[item["site"]],plan=str(path),inputs=fingerprints([path])))
    save(a.output/"frontier.json",dict(passes=passes,inputs=pins,scope="Native arm and unchanged 23-point drive candidates only."))
    print(json.dumps(dict(route_qualified=[p["sites"][0] for p in passes])),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("campaign","snapshot","reference","catalogue","trees","terrain","drift","output"):
        p.add_argument("--"+name,type=lambda v:Path(v).resolve(),required=True)
    p.add_argument("--parks-per-fruit",type=int,choices=(2,3,4,5,6),default=4)
    run(p.parse_args())
