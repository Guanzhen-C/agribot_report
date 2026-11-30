"""Find additional original fruit at already witnessed poses along the original 23-point route."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml

from . import orchard_stowed_collection as batch
from .anchored_reach import planning_session
from .approach_capture import fingerprints, require_hashes
from .full_orchard_arm_preflight import SCHEMA as NATIVE, local_fruit, qualify
from .full_orchard_coverage import arm_envelope
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid
from .orchard_new_station_collection import RESERVED
from .park_reach_search import Wood


def original_stops(ledger, progress):
    for name, entry in ledger["sites"].items():
        for true in reversed(entry["full_route"]):
            proof = Path(true["run"])/"episodes"/name/"accepted.json"
            if proof.is_file() and batch.source_pose(proof, name) is not None:
                found = read(proof)
                require_hashes(found["inputs"])
                yield name, proof, found["actual_base_in_world"], "witnessed_between_original_waypoints"
                break
        for item in progress["sites"][name]["stationary_native"]:
            evidence = Path(item["proof"])
            original = evidence.parent/"physical_pick.json"
            captured = read(original)
            if captured["site"] != name or len(captured["tray_positions"]) != 5:
                raise ValueError("Stationary source is not a real original pick")
            require_hashes(captured["evidence"])
            yield name, original, captured["base_in_world"], "witnessed_stationary_pick"


def prepare(root, ledger_path, progress_path, catalogue, previous, output, count):
    fixed, coverage, raw = [root/name for name in ("fixed_route.json", "aisle_fruit_coverage.json", "route_fruit_inventory.json")]
    plan, full, inventory, ledger, progress, catalog = map(read, (fixed, coverage, raw, ledger_path, progress_path, catalogue))
    indices = {c["site"]: c for c in catalog["sites"]}
    if ([r["waypoint"] for r in inventory["anchors"]] != list(range(1,24)) or
            [r["pose"] for r in inventory["anchors"]] != plan["waypoints"] or full["full_waypoints"] != inventory["anchors"] or
            indices.keys() != ledger["sites"].keys() or indices.keys() != progress["sites"].keys() or
            any((c["tree"], c["socket_pose"]) != (indices[c["site"]]["tree"], indices[c["site"]]["socket_pose"])
                for c in inventory["rows"]) or catalog["source"] != plan["source"]):
        raise ValueError("Require the catalogued native scene and identical 23-waypoint route")
    source, wood_path = Path(plan["source"]), Path(catalog["wood_cache"])
    files = [fixed, coverage, raw, ledger_path, progress_path, catalogue, wood_path, Path(__file__)]
    pins = plan["inputs"] | full["inputs"] | progress["inputs"] | catalog["fingerprints"] | fingerprints(files)
    prior = set()
    for folder in previous:
        path = folder/"protocol.json"
        data = read(path)
        pins |= data["inputs"] | fingerprints([path])
        prior.update(c["site"] for c in data["tasks"])
    require_hashes(pins)
    grid = Grid.read(Path(plan["map"]))
    wood = read(wood_path)
    clear_wood = replace(grid, pixels=grid.collision_projection(wood["vertices_in_world"], wood["triangles"], WOOD_BAND)[0])
    nav = source/"rdk/nav2.yaml"
    collision_polygon = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    pivot, reach = arm_envelope(source/"rdk/arm_moveit.yaml")
    landmarks = np.asarray(inventory["samples"])
    nearest = cKDTree(landmarks[:,1:3])
    unique, stops = set(), []
    for site, proof, base, origin in original_stops(ledger, progress):
        r = Rotation.from_quat(base[3:])
        roll, pitch, yaw = r.as_euler("xyz")
        p = [*base[:2], float(yaw)]
        key = tuple(round(x,3) for x in p)
        if (key in unique or max(abs(roll),abs(pitch)) > .15 or not
                (grid.covers_footprint(p, collision_polygon) and clear_wood.covers_footprint(p, collision_polygon))):
            continue
        unique.add(key)
        gap, anchor = nearest.query(base[:2])
        if gap > 1.5:
            continue
        witnessed = dict(site=site, base=base, park=p, proof=str(proof), witness=origin, arc_m=float(landmarks[anchor,0]),
                         measurement_gap_m=float(gap))
        stops.append((witnessed, np.asarray(base[:3])+r.apply(pivot), r))
    if not stops:
        raise ValueError("Do not seed new candidates from an invented body pose")
    spatial = cKDTree([s[1] for s in stops])
    available = defaultdict(list)
    for site, r in indices.items():
        observed = progress["sites"][site]
        if (r["tree"] in RESERVED or site in prior or observed["whole_route_demonstrations"] or observed["stationary_native"]):
            continue
        socket = np.asarray(r["socket_pose"])
        tip = socket[:3]+Rotation.from_euler("xyz",socket[3:]).apply([0.,0.,.020])
        for i in spatial.query_ball_point(tip, reach+.012):
            park, shoulder, orientation = stops[i]
            ray = orientation.inv().apply(tip-shoulder)
            distance = float(np.linalg.norm(ray))
            # Ranking only; a pose not sampled here is not a global impossibility.
            cost = abs(distance-.68*reach)+.12*max(0., .08-ray[0])+.06*park["measurement_gap_m"]
            available[site].append(dict(**park, source_site=park["site"], distance_m=distance, rank=float(cost)))
    chosen = []
    for site, parks in available.items():
        ordered = sorted(parks, key=lambda p: p["rank"])
        first = ordered[0]
        second = next((p for p in ordered[1:] if math.dist(p["park"][:2], first["park"][:2]) > .10 or
                       abs(math.remainder(p["park"][2]-first["park"][2], math.tau)) > .18), None)
        chosen.append(dict(site=site, tree=indices[site]["tree"], park=first["park"],
                           fruit_xyz=indices[site]["socket_pose"][:3], stops=[first]+([second] if second else [])))
    sample = batch.diverse(chosen,count)
    if not sample:
        raise RuntimeError("No unresolved fruit lie in the bound of the witnessed native stations")
    pins |= fingerprints([nav,grid.path,grid.image_path,*(Path(p["proof"]) for r in sample for p in r["stops"])])
    output.mkdir(parents=True,exist_ok=False)
    save(output/"protocol.json", dict(inputs=pins, catalogue=str(catalogue), stops=len(stops), candidates=sample,
        geometric_case_count=len(chosen), total_original_fruit=len(indices),
        scope="Only original measured parking and reach upper bound. No motion, grasp, or deposit shown."))
    print(json.dumps(dict(witnessed_body_poses=len(stops), unresolved_fruit_with_pose=len(chosen), scheduled=len(sample))),flush=True)


def native(out, angles):
    path = out/"protocol.json"
    cfg = read(path)
    inputs = cfg["inputs"] | fingerprints([path,Path(__file__).with_name("chain_oracle.py")])
    require_hashes(inputs)
    catalog = read(Path(cfg["catalogue"]))
    forest = Wood(read(Path(catalog["wood_cache"])))
    stock = {s["site"] for s in catalog["sites"] if s["site"].startswith("harvest_apple_")}
    results, receipts = [],[]
    with planning_session(out,catalog) as oracle:
        for row in cfg["candidates"]:
            site, attempts = row["site"], []
            for visit in row["stops"]:
                base = visit["base"]
                xyz,triangles = forest.near(base)
                actors = local_fruit(catalog["sites"], site, base, stock|{site})
                oracle.configure(base, xyz, triangles.tolist(), actors, site)
                result = qualify(oracle,angles)
                witness = dict(pose=visit["park"],arc_m=visit["arc_m"], source_pick=visit["source_site"],
                               parked_proof=visit["proof"],source=visit["witness"])
                attempts.append(result | dict(park=witness,estimated_base=base,
                    measurement_gap_m=visit["measurement_gap_m"],perturbations_passing=0))
            passed = [a for a in attempts if a["state"]=="complete_chain_found" and a["measurement_gap_m"]<=1.]
            row = dict(site=site,tree=row["tree"],parks=attempts,passing=passed)
            results.append(row)
            individual = out/f"station_{len(results):03d}.json"
            save(individual,row)
            receipts.append(individual)
            print(json.dumps(dict(site=site,passing=len(passed),states=Counter(a["state"] for a in attempts))),flush=True)
    require_hashes(inputs)
    save(out/"arm_preflight.json",dict(schema=NATIVE,inputs=inputs|fingerprints(receipts),results=results,
        scope="Native MoveIt at previously witnessed pose; physical contact/custody and actual pickup still unverified."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","native"))
    path=lambda s:Path(s).resolve()
    for name in ("root","ledger","progress","catalogue","output"):
        p.add_argument("--"+name,type=path,required=name=="output")
    p.add_argument("--previous",type=path,action="append",default=[])
    p.add_argument("--count",type=int,default=24)
    p.add_argument("--angles",type=int,default=7)
    a=p.parse_args()
    if a.command=="prepare":
        if not all((a.root,a.ledger,a.progress,a.catalogue)) or not 1<=a.count<=80:
            p.error("Register the original route, ledger, progress, catalogue and search count")
        prepare(a.root,a.ledger,a.progress,a.catalogue,a.previous,a.output,a.count)
    else:
        native(a.output,a.angles)
