"""Propose new original-route parks using the original Gazebo wheel support mesh."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_arm_preflight import PERTURBATIONS
from .full_orchard_collect import ordered_passages, read_trace
from .full_orchard_coverage import SCHEMA as COVERAGE
from .full_orchard_dataset import SCHEMA as LEDGER
from .full_orchard_lane_extension import ABSENT, SCHEMA as EXTENSION
from .full_orchard_park_atlas import shortlist
from .full_orchard_rolling_campaign import FAILURES, LEAD_M, lane_clear, lane_gap, lane_index, same_park
from .full_orchard_route import SCHEMA as INVENTORY
from .full_orchard_teacher_hints import arrival_sign, past_evidence
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid
from .park_reach_search import model_pose, park_residual, wheel_offset
from .terrain_replay import registered_mesh


SCHEMA = "stock-orchard-ground-supported-park-hypotheses-v1"
BASE_TILT_LIMIT = .15
HELD_LIMITS = np.array([.035, .075, .075])  # Height, roll, pitch; never a live clearance override.


def angular(pose):
    return Rotation.from_quat(pose[3:]).as_euler("xyz")


def calibrate(mesh, offsets, clearance, stops):
    groups = defaultdict(list)
    for r in stops:
        groups[r["run"]].append((r["request"], r["base"]))
    if len(groups) < 3 or len(stops) < 12:
        raise ValueError("Ground fitting needs measured parked poses from three complete drives")
    fits = {k:[park_residual(mesh, offsets, clearance, command, base) for command,base in rows]
            for k,rows in groups.items()}
    held_out = []
    for key, rows in groups.items():
        other = np.median([r for name, values in fits.items() if name != key for r in values], axis=0)
        for command, actual in rows:
            predicted = model_pose(mesh, offsets, clearance, command, other)
            delta = np.r_[np.subtract(predicted[:3],actual[:3]), angular(predicted)-angular(actual)]
            delta[3:] = [math.remainder(v, math.tau) for v in delta[3:]]
            held_out.append(dict(run=key, request=command, measured=actual, forecast=predicted,
                                  error=delta.tolist()))
    errors = np.array([r["error"] for r in held_out])
    peak = np.max(abs(errors),axis=0)
    if (peak[[2,3,4]] > HELD_LIMITS).any():
        raise ValueError("Held-drive terrain estimates do not meet the predeclared pilot error checks")
    median = np.median([r for values in fits.values() for r in values], axis=0)
    return median, peak, held_out


def directed_parks(target):
    forward = (.14, .27, .40, .53, .66)
    sides = (-.53, -.40, -.27, -.14, 0., .14, .27, .40, .53)
    variants = np.asarray(list(product((0., math.pi), (-.24, -.12, 0., .12, .24), forward, sides)))
    yaw = (variants[:, 0]+variants[:, 1]+np.pi)%(2*np.pi)-np.pi
    x, y = variants[:, 2:].T
    return np.column_stack((target[0]-x*np.cos(yaw)+y*np.sin(yaw), target[1]-x*np.sin(yaw)-y*np.cos(yaw), yaw))


def route_station(distance, indices, center, yaw, limit):
    for d, i in zip(distance, indices, strict=True):
        if d > limit:
            return None
        if abs(math.remainder(center[i,3]-yaw,math.tau)) <= .38:
            return float(center[i,0]),float(d)
    return None


def predicted_states(mesh, offsets, clearance, command, median):
    baseline = median.copy()
    baseline[[0,1,5]] = 0.
    nominal = model_pose(mesh,offsets,clearance,command,baseline)
    actual = model_pose(mesh,offsets,clearance,command,median)
    perturbed = []
    for along, yaw in PERTURBATIONS:
        v = median.copy()
        v[0],v[5] = along,yaw
        perturbed.append(model_pose(mesh,offsets,clearance,command,v))
    return nominal, actual, perturbed


def admissible(station, estimates, pivot, target, stretch, peak, stock, wood, footprint):
    if any(np.any(abs(angular(p)[:2])+peak[3:5] > BASE_TILT_LIMIT) for p in estimates):
        return None
    distances = [float(np.linalg.norm(np.asarray(p[:3])+Rotation.from_quat(p[3:]).apply(pivot)-target))
                 for p in estimates]
    if max(distances) > stretch:
        return None
    if not lane_clear(stock,footprint,station) or not lane_clear(wood,footprint,station):
        return None
    for p in estimates:
        arrived = [*p[:2],float(angular(p)[2])]
        if not stock.covers_footprint(arrived,footprint) or not wood.covers_footprint(arrived,footprint):
            return None
    return distances


def run(a):
    fixed, inventory = a.campaign/"fixed_route.json", a.campaign/"route_fruit_inventory.json"
    route, original, cover, atlas, ledger, catalog = map(read,(fixed,inventory,a.coverage,a.extension,a.ledger,a.catalogue))
    names = {r["site"]:(r["tree"],r["socket_pose"]) for r in original["rows"]}
    if ((original["schema"],cover["schema"],atlas["schema"],ledger["schema"]) != (INVENTORY,COVERAGE,EXTENSION,LEDGER) or
            route["waypoints"] != [r["pose"] for r in cover["full_waypoints"]] or len(route["waypoints"]) != 23 or
            names != {r["site"]:(r["tree"],r["socket_pose"]) for r in catalog["sites"]} or
            names != {r["site"]:(r["tree"],r["socket_pose"]) for r in cover["rows"]} or
            names.keys() != ledger["sites"].keys() or Path(catalog["source"]).resolve() != Path(route["source"]).resolve()):
        raise ValueError("Ground tests must preserve the stock orchard, original geometry and exact twenty-three-point route")
    source = Path(route["source"])
    nav, vehicle, world = source/"rdk/nav2.yaml", source/"vehicle.sdf", source/"world.sdf"
    terrain_path, terrain, wheels = registered_mesh(world,vehicle)
    clearance = wheel_offset(vehicle)
    full = a.reference/"verified_collection.json"
    truth_file = a.reference/"nav_truth.jsonl"
    proof, trace = read(full), read_trace(truth_file)
    if not proof["full_route"] or len(ordered_passages(trace,route["waypoints"])) != 23:
        raise ValueError("Require actual complete-route support evidence")
    visits, witnessed, drive = past_evidence(a.run,a.calibrate_run)
    for folder in a.calibrate_run:
        if not read(folder/"verified_collection.json")["full_route"]:
            raise ValueError("Do not fit the terrain model on an incomplete drive")
    bias = arrival_sign(witnessed)
    median, peak, held = calibrate(terrain,wheels,clearance,witnessed)
    if math.copysign(1.,median[0]) != math.copysign(1.,bias["median_m"]):
        raise ValueError("Parking and terrain calibration disagree")

    stock = Grid.read(Path(route["map"]))
    wood_path = Path(catalog["wood_cache"])
    mesh = read(wood_path)
    wood_pixels, projection = stock.collision_projection(mesh["vertices_in_world"],mesh["triangles"],WOOD_BAND)
    wood = replace(stock,pixels=wood_pixels)
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    signed = original["inputs"]|route["inputs"]|cover["inputs"]|atlas["inputs"]|ledger["inputs"]|catalog["fingerprints"]|proof["inputs"]|drive
    signed |= fingerprints([fixed,inventory,a.extension,a.coverage,a.ledger,a.catalogue,terrain_path,world,vehicle,
                            nav,stock.path,stock.image_path,wood_path,full,truth_file,Path(__file__)])
    require_hashes(signed)
    center = np.asarray(original["samples"][::2])
    anchor_arc = np.asarray([r["arc_m"] for r in original["anchors"]])
    span = LEAD_M+.35
    center = center[(center[:,0] > span)&(np.min(abs(center[:,:1]-anchor_arc),axis=1) > span)]
    route_index = cKDTree(center[:,1:3])
    observed, direction = lane_index([trace])
    failed = defaultdict(list)
    for visit in visits:
        if visit["status"] in FAILURES:
            failed[visit["site"]].append(visit["park"]["pose"])
    focus = {r["site"] for r in atlas["sites"] if r["baseline"]==ABSENT and not r["atlas_parks"] and
             not ledger["sites"][r["site"]]["full_route"]} - set(a.exclude)
    pivot = np.asarray(cover["pivot_in_base"])
    stretch = cover["distal_length_m"]+cover["allowance_m"]
    reports, candidates, counters = [],{},Counter()
    for name in sorted(focus):
        tree, socket = names[name]
        target = np.asarray(socket[:3])+Rotation.from_euler("xyz",socket[3:]).apply([0.,0.,.02])
        raw = directed_parks(target)
        gaps, ids = route_index.query(raw[:,:2],k=min(192,len(center)))
        shortlist_rows = []
        for j, command in enumerate(raw.tolist()):
            old = lane_gap(observed,direction,command)
            if (old is not None and old <= .35) or any(same_park(command,f) for f in failed[name]):
                continue
            route_point = route_station(gaps[j],ids[j],center,command[2],a.detour)
            if route_point is not None:
                arc,offset = route_point
                shortlist_rows.append((offset+.18*abs(math.sin(command[2])),arc,offset,command,old))
        options = []
        for _, arc,offset,command,old in sorted(shortlist_rows,key=lambda r:r[:3])[:a.check_budget]:
            if any(same_park(command,r["pose"]) for r in options):
                continue
            try:
                nominal, arrived, variants = predicted_states(terrain,wheels,clearance,command,median)
            except ValueError:
                counters["missing_ground"] += 1
                continue
            required = [nominal,arrived,variants[bias["perturbation"]]]
            distances = admissible(command,required,pivot,target,stretch,peak,stock,wood,footprint)
            if distances is None:
                counters["geometry_or_footprint_veto"] += 1
                continue
            options.append(dict(pose=command,arc_m=arc,ground_model=SCHEMA,route_offset_m=offset,
                                measured_same_heading_gap_m=old,models=[nominal,arrived,*variants],
                                rank_cost=abs(distances[1]-.76*stretch)+.18*offset,geometry_radii_m=distances))
            if len(options)==4:
                break
        if options:
            options.sort(key=lambda r:r["rank_cost"])
            candidates[name] = options
        reports.append(dict(site=name,tree=tree,generated=len(raw),checked_up_to=a.check_budget,atlas_parks=options,
                            sector=int(np.searchsorted(anchor_arc,options[0]["arc_m"])) if options else None,
                            prior_arm_tested_poses=0,status="untested_candidate_poses" if options else "still_unresolved"))
    sites = shortlist(reports,a.limit)
    a.output.mkdir(parents=True,exist_ok=False)
    registration = a.output/"ground_park_hypotheses.json"
    save(registration,dict(schema=SCHEMA,inputs=signed,sites=sites,diagnostic_scope=len(focus),found=len(candidates),
                           heldout=held,heldout_peak=peak.tolist(),median=median.tolist(),bias=bias,
                           collision_overlay=projection,detections=counters,rows=reports,
                           scope="On-disk terrain hypothesis only; retain unmatched fruit and require native planning and live verification."))
    rows = [r|dict(parks=candidates[r["site"]]) if r["site"] in sites else r for r in cover["rows"]]
    save(a.output/"coverage.json",cover|dict(rows=rows,inputs=signed|fingerprints([registration])))
    print(json.dumps(dict(reviewed=len(focus),with_new_pose=len(candidates),next_batch=len(sites),
                          holds=len(held),peak_error=peak.tolist(),checks=counters)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    path=lambda value:Path(value).resolve()
    for key in ("campaign","extension","coverage","ledger","catalogue","reference","output"):
        p.add_argument("--"+key,type=path,required=True)
    for key in ("run","calibrate-run"):
        p.add_argument("--"+key,type=path,action="append",required=True)
    p.add_argument("--exclude",action="append",default=[])
    p.add_argument("--limit",type=int,default=36)
    p.add_argument("--detour",type=float,default=1.9)
    p.add_argument("--check-budget",type=int,default=48)
    a=p.parse_args()
    if not (1<=a.limit<=60 and .8<=a.detour<=2.3 and 12<=a.check_budget<=120):
        p.error("Use bounded hypotheses near the original route")
    run(a)
