"""Recheck formerly solved orchard approaches without an observed lane witness."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from . import full_orchard_ground_arm as ground_arm
from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import read_trace
from .full_orchard_ground_parks import SCHEMA, admissible, predicted_states
from .full_orchard_grouped_parks import passing_perturbations
from .full_orchard_multilane_queue import DriveLane, validate_reference, witness
from .full_orchard_rolling_campaign import FAILURES, LEAD_M, same_park
from .full_orchard_teacher_hints import past_evidence
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid
from .park_reach_search import SEARCH_ANGLES, wheel_offset
from .terrain_replay import registered_mesh


MAX_ROUTE_OFFSET_M = 1.9
PASS = [1,1,1,1]


def route_offset(samples, arc, pose):
    local = samples[np.searchsorted(samples[:,0],arc-1.5):np.searchsorted(samples[:,0],arc+1.5,side="right")]
    return min((math.dist(row[1:3],pose[:2]) for row in local
                if abs(math.remainder(row[3]-pose[2],math.tau)) <= .38),default=math.inf)


def proposal(a):
    root = a.campaign
    fixed, inventory, coverage = root/"fixed_route.json",root/"route_fruit_inventory.json",root/"stow_ranked_candidate_queue/preferred_coverage.json"
    snapshot = read(a.snapshot)
    ledger = Path(snapshot["ledger"])
    route,original,cover,data,terrain,catalog = map(read,(fixed,inventory,coverage,ledger,a.terrain,a.catalogue))
    anchors = cover["full_waypoints"]
    all_sites = {r["site"]:r for r in cover["rows"]}
    keys = lambda rows: {r["site"]:(r["tree"],r["socket_pose"]) for r in rows}
    if (len(anchors)!=23 or [r["pose"] for r in anchors]!=route["waypoints"] or
            keys(cover["rows"])!=keys(original["rows"]) or keys(cover["rows"])!=keys(catalog["sites"]) or
            all_sites.keys()!=data["sites"].keys() or Path(catalog["source"]).resolve()!=Path(route["source"]).resolve()):
        raise ValueError("Use all original fruit positions, the exact original route and the unmodified orchard")
    history = list(dict.fromkeys(map(Path,snapshot["runs"])))
    visits,_,actual = past_evidence(history,[])
    signed = snapshot["inputs"]|cover["inputs"]|original["inputs"]|route["inputs"]|data["inputs"]|terrain["inputs"]|catalog["fingerprints"]|actual
    signed |= fingerprints([fixed,inventory,coverage,ledger,a.terrain,a.snapshot,a.catalogue,Path(__file__)])
    lanes = []
    for run in history:
        proof = run/"verified_collection.json"
        if not proof.is_file():
            continue
        protocol, raw = run/"capture_protocol.json",run/"nav_truth.jsonl"
        plan = Path(read(protocol)["plan"])
        witness_drive, claimed = read(proof),read(plan)
        trace = read_trace(raw)
        validate_reference(claimed,witness_drive,route,trace)
        signed |= witness_drive["inputs"]|claimed["inputs"]|fingerprints([proof,protocol,raw,plan])
        lanes.append(DriveLane.build(run,trace))
    if len(lanes)<2:
        raise ValueError("Require multiple verified historic lane traces before excluding their parks")
    src = Path(route["source"])
    world,vehicle,nav = src/"world.sdf",src/"vehicle.sdf",src/"rdk/nav2.yaml"
    ground,mesh,wheels = registered_mesh(world,vehicle)
    wheel = wheel_offset(vehicle)
    grid = Grid.read(Path(route["map"]))
    wood_path = Path(catalog["wood_cache"])
    forest = read(wood_path)
    wood = replace(grid,pixels=grid.collision_projection(forest["vertices_in_world"],forest["triangles"],WOOD_BAND)[0])
    hull = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    signed |= fingerprints([world,vehicle,nav,ground,wood_path,grid.path,grid.image_path])
    require_hashes(signed)
    median,peak = np.array(terrain["median"]),np.array(terrain["heldout_peak"])
    side = terrain["bias"]["perturbation"]
    if terrain["schema"]!=SCHEMA or side not in (0,1):
        raise ValueError("Use a sealed terrain calibration and its measured stopping bias")
    pivot = np.array(cover["pivot_in_base"])
    reach = cover["distal_length_m"]+cover["allowance_m"]
    stations = np.array(original["samples"])
    failed = defaultdict(list)
    for visit in visits:
        if visit["status"] in FAILURES:
            failed[visit["site"]].append(visit["park"]["pose"])
    counts,found = Counter(),defaultdict(list)
    seen = set()
    for path in sorted(set(a.arm)):
        r = read(path)
        if r["schema"] != ground_arm.ARM:
            raise ValueError("Follow only actual native preflight reports")
        require_hashes(r["inputs"])
        signed |= r["inputs"]|fingerprints([path])
        for old in r["results"]:
            site = old["site"]
            if old["tree"] != all_sites[site]["tree"]:
                raise ValueError("A native report changed the original tree association")
            if data["sites"][site]["full_route"]:
                continue
            x = all_sites[site]["socket_pose"]
            target = np.array(x[:3])+Rotation.from_euler("xyz",x[3:]).apply([0.,0.,.02])
            for proof in old["passing"]:
                if side not in passing_perturbations(proof):
                    continue
                park = proof["park"]
                pose,arc = park["pose"],park["arc_m"]
                identity = (site,tuple(pose))
                if identity in seen:
                    continue
                seen.add(identity)
                if witness(lanes,pose,.35) or any(same_park(pose,v) for v in failed[site]):
                    counts["already_witnessed_or_refused"]+=1
                    continue
                offset = route_offset(stations,arc,pose)
                if (offset>MAX_ROUTE_OFFSET_M or arc<LEAD_M+.35 or
                        min(abs(row["arc_m"]-arc) for row in anchors)<LEAD_M+.35):
                    counts["outside_route_neighbourhood"]+=1
                    continue
                try:
                    nominal,expected,bounds = predicted_states(mesh,wheels,wheel,pose,median)
                except ValueError:
                    counts["unknown_wheel_support"]+=1
                    continue
                distances = admissible(pose,[nominal,expected,bounds[side]],pivot,target,reach,peak,grid,wood,hull)
                if distances is None:
                    counts["clearance_reach_or_tilt_veto"]+=1
                    continue
                found[site].append(park|dict(models=[nominal,expected,*bounds],route_offset_m=offset,
                    rank_cost=abs(distances[1]-.76*reach),old_native_angle=proof["angle"],prior_arm_receipt=str(path)))
    require_hashes(signed)
    a.output.mkdir(parents=True,exist_ok=False)
    rows = [dict(site=s,tree=all_sites[s]["tree"],atlas_parks=sorted(offers,key=lambda v:v["rank_cost"]))
            for s,offers in sorted(found.items())]
    calibrated = a.output/"ground_park_hypotheses.json"
    save(calibrated,dict(schema=SCHEMA,inputs=signed,bias=terrain["bias"],sites=[r["site"] for r in rows],rows=rows,
         counts=counts,scope="Prior native chain and bounded terrain hypotheses; not actual parking or collection."))
    pins = {r["site"]:r["atlas_parks"] for r in rows}
    save(a.output/"coverage.json",cover|dict(inputs=signed|fingerprints([calibrated]),rows=[
         r|dict(parks=pins[r["site"]]) if r["site"] in pins else r for r in cover["rows"]]))
    print(json.dumps(dict(sites=list(pins),geometry_count=sum(map(len,pins.values())),vetoes=counts)),flush=True)


def common_chain(oracle,setup,site,park,side,maximum):
    nominal,expected,*bounds = park["models"]
    az,el = park["old_native_angle"]
    angles = list(dict.fromkeys([(az,el),(az-.15,el),(az+.15,el),(az,el-.1),(az,el+.1),*SEARCH_ANGLES]))
    checked = []
    result = dict(park=park,estimated_base=nominal,measurement_gap_m=park["route_offset_m"],terrain_based=True,checked=checked)
    for angle in angles[:maximum]:
        setup(site,nominal)
        first = oracle.check(*angle)
        row = dict(angle=angle,nominal=first)
        checked.append(row)
        if first["labels"] != PASS:
            continue
        setup(site,expected)
        row["expected"] = dict(base=expected,**oracle.check(*angle))
        if row["expected"]["labels"] != PASS:
            continue
        setup(site,bounds[side])
        row["arrival"] = dict(base=bounds[side],**oracle.check(*angle))
        if row["arrival"]["labels"] == PASS:
            branches = [dict(base=p,labels=None) for p in bounds]
            branches[side] = row["arrival"]
            return result|dict(state="complete_chain_found",angle=angle,perturbations=branches,
                               median_forecast=row["expected"],perturbations_passing=1)
    return result|dict(state="unresolved_common_approach",perturbations_passing=0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    children = p.add_subparsers(dest="command",required=True)
    propose, inspect = children.add_parser("propose"),children.add_parser("arm")
    path = lambda value: Path(value).resolve()
    for child,keys in ((propose,("campaign","snapshot","terrain","catalogue","output")),
                       (inspect,("proposal","catalogue","output"))):
        for key in keys:
            child.add_argument("--"+key,type=path,required=True)
    propose.add_argument("--arm",type=path,action="append",required=True)
    inspect.add_argument("--site",action="append",default=[])
    inspect.add_argument("--parks",type=int,choices=range(1,5),default=3)
    inspect.add_argument("--angles",type=int,choices=range(1,25),default=12)
    args = p.parse_args()
    if args.command=="propose":
        proposal(args)
    else:
        with patch.object(ground_arm,"inspect_park",common_chain):
            ground_arm.run(args)
