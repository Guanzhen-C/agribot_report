"""Propose new vehicle goals around previously collision-checked arm poses."""

import argparse
from collections import Counter,defaultdict
from dataclasses import replace
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_arm_preflight import SCHEMA as ARM
from .full_orchard_ground_parks import SCHEMA,admissible,angular,predicted_states
from .full_orchard_grouped_parks import passing_perturbations
from .full_orchard_offlane_recovery import MAX_ROUTE_OFFSET_M
from .full_orchard_rolling_campaign import FAILURES,LEAD_M,same_park
from .full_orchard_teacher_hints import past_evidence
from .joint_stations import WOOD_BAND,read,save
from .mobile_map import Grid
from .park_reach_search import local_xy,wheel_offset
from .terrain_replay import registered_mesh


MAX_SHIFT_M = .60
ANCHOR_MARGIN_M = LEAD_M+.35


def compensated_request(base,residual):
    yaw = math.remainder(angular(base)[2]-residual[5],math.tau)
    position = np.asarray(base[:2])-local_xy(residual[:2],yaw)
    return [*position.tolist(),yaw]


def identity(park):
    return tuple(round(v,4) for v in (*park[:2],math.sin(park[2]),math.cos(park[2])))


def neighbourhood(proof,median):
    original=proof["park"]["pose"]
    solved=[proof["estimated_base"]]+[p["base"] for p in proof["perturbations"] if p["labels"]==[1]*4]
    result={}
    for base in solved:
        goal=compensated_request(base,median)
        for along,side,rotate in product((0.,-.13,.13,-.26,.26),(0.,-.14,.14,-.28,.28),(0.,-.12,.12)):
            xy=(np.asarray(goal[:2])+local_xy((along,side),goal[2])).tolist()
            pose=[*xy,math.remainder(goal[2]+rotate,math.tau)]
            if math.dist(original[:2],pose[:2])>MAX_SHIFT_M:
                continue
            rank=math.hypot(along,side)+.28*abs(rotate)+.04*math.dist(original[:2],pose[:2])
            key=identity(pose)
            if key not in result or result[key][0]>rank:
                result[key]=(rank,pose,base)
    return result.values()


def project(samples,old_arc,pose,anchors):
    ends=np.searchsorted(samples[:,0],[old_arc-1.5,old_arc+1.5])
    nearby=[(math.dist(row[1:3],pose[:2]),abs(row[0]-old_arc),float(row[0])) for row in samples[ends[0]:ends[1]]
            if abs(math.remainder(row[3]-pose[2],math.tau))<=.38 and row[0]>=ANCHOR_MARGIN_M and
            min(abs(row[0]-a) for a in anchors)>=ANCHOR_MARGIN_M]
    if not nearby:
        return None
    offset,_,arc=min(nearby)
    return (arc,offset) if offset<=MAX_ROUTE_OFFSET_M else None


def run(a):
    root=a.campaign
    fixed,source,registry=root/"fixed_route.json",root/"stow_ranked_candidate_queue/preferred_coverage.json",root/"route_fruit_inventory.json"
    receipt=read(a.snapshot)
    ledger=Path(receipt["ledger"])
    route,cover,inv,cat,baseline,bank,offlane,data=map(read,(fixed,source,registry,a.catalogue,a.terrain,a.lane_bank,a.offlane,ledger))
    keys=lambda rows:{r["site"]:(r["tree"],r["socket_pose"]) for r in rows}
    locations={r["site"]:r for r in cover["rows"]}
    anchors=[r["arc_m"] for r in cover["full_waypoints"]]
    if (len(anchors)!=23 or [r["pose"] for r in cover["full_waypoints"]]!=route["waypoints"] or
            keys(cover["rows"])!=keys(inv["rows"]) or keys(cover["rows"])!=keys(cat["sites"]) or
            locations.keys()!=data["sites"].keys() or Path(cat["source"]).resolve()!=Path(route["source"]).resolve() or
            baseline["schema"]!=SCHEMA or offlane["schema"]!=ARM or offlane.get("basis")!=SCHEMA):
        raise ValueError("Use the stock orchard, original identities, and twenty-three ordered waypoints")
    paths=[a.snapshot,ledger,fixed,source,registry,a.catalogue,a.terrain,a.lane_bank,a.offlane,Path(__file__)]
    signed=fingerprints(paths)|cat["fingerprints"]
    for record in (receipt,route,cover,inv,baseline,bank,offlane,data):
        require_hashes(record["inputs"])
        signed|=record["inputs"]
    actual,_,safety=past_evidence(list(map(Path,receipt["runs"])),[])
    signed|=safety
    blocked=defaultdict(list)
    for r in actual:
        if r["status"] in FAILURES:
            blocked[r["site"]].append(r["park"]["pose"])
    reserved={s for s,r in data["sites"].items() if r["full_route"]}|set(a.exclude)
    reserved|={r["site"] for r in bank["original_fruit"] if r["parks"]}
    reserved|={r["site"] for r in offlane["results"] if r["passing"]}
    refs,seen=defaultdict(list),defaultdict(set)
    for path in sorted(set(a.arm)):
        report=read(path)
        if report["schema"]!=ARM:
            raise ValueError("Only verified native arm receipts are valid reference poses")
        require_hashes(report["inputs"])
        signed|=report["inputs"]|fingerprints([path])
        for row in report["results"]:
            site=row["site"]
            if row["tree"]!=locations[site]["tree"]:
                raise ValueError("An earlier plan changed the original tree association")
            if site in reserved:
                continue
            seen[site].update(identity(r["park"]["pose"]) for r in row["parks"])
            refs[site].extend((p,path) for p in row["passing"] if passing_perturbations(p))
    src=Path(route["source"])
    world,vehicle,nav=src/"world.sdf",src/"vehicle.sdf",src/"rdk/nav2.yaml"
    floor,ground,wheels=registered_mesh(world,vehicle)
    clearance=wheel_offset(vehicle)
    grid=Grid.read(Path(route["map"]))
    woodp=Path(cat["wood_cache"])
    wood3=read(woodp)
    wood=replace(grid,pixels=grid.collision_projection(wood3["vertices_in_world"],wood3["triangles"],WOOD_BAND)[0])
    hull=json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    signed|=fingerprints([world,vehicle,nav,floor,grid.path,grid.image_path,woodp])
    require_hashes(signed)
    median,peak=np.array(baseline["median"]),np.array(baseline["heldout_peak"])
    side=baseline["bias"]["perturbation"]
    if side not in (0,1) or side!=bank["bias"]["perturbation"]:
        raise ValueError("Do not retarget with a different arrival-bias direction")
    pivot,reach=np.array(cover["pivot_in_base"]),cover["distal_length_m"]+cover["allowance_m"]
    samples=np.array(inv["samples"])
    vetoes,rows=Counter(),[]
    for site,r in sorted(refs.items()):
        if not r:
            continue
        socket=locations[site]["socket_pose"]
        target=np.array(socket[:3])+Rotation.from_euler("xyz",socket[3:]).apply([0.,0.,.02])
        moves={}
        for proof,path in r:
            for rank,pose,base in neighbourhood(proof,median):
                key=identity(pose)
                if key in seen[site] or any(same_park(pose,f) for f in blocked[site]):
                    continue
                if key not in moves or moves[key][0]>rank:
                    moves[key]=(rank,pose,base,proof,path)
        parks=[]
        for rank,pose,base,proof,path in sorted(moves.values(),key=lambda m:m[:2])[:a.limit_per_site]:
            if any(same_park(pose,p["pose"]) for p in parks):
                continue
            where=project(samples,proof["park"]["arc_m"],pose,anchors)
            if where is None:
                vetoes["original_route_neighbourhood"]+=1
                continue
            arc,gap=where
            try:
                nominal,expected,bounds=predicted_states(ground,wheels,clearance,pose,median)
            except ValueError:
                vetoes["missing_wheel_support"]+=1
                continue
            reach_check=admissible(pose,[nominal,expected,bounds[side]],pivot,target,reach,peak,grid,wood,hull)
            if reach_check is None:
                vetoes["stock_wood_tilt_or_reach"]+=1
                continue
            parks.append(dict(pose=pose,arc_m=arc,route_offset_m=gap,models=[nominal,expected,*bounds],
                              rank_cost=rank+.1*gap,old_native_angle=proof["angle"],prior_arm_receipt=str(path),
                              prior_solved_base=base,prior_request=proof["park"]["pose"]))
            if len(parks)==a.parks:
                break
        if parks:
            rows.append(dict(site=site,tree=locations[site]["tree"],atlas_parks=parks))
    require_hashes(signed)
    a.output.mkdir(parents=True,exist_ok=False)
    prop=a.output/"ground_park_hypotheses.json"
    options={r["site"]:r["atlas_parks"] for r in rows}
    save(prop,dict(schema=SCHEMA,inputs=signed,bias=baseline["bias"],rows=rows,sites=list(options),vetoes=vetoes,
                   scope="New clearance-checked requests; retained previously solved approach is just a native search seed."))
    save(a.output/"coverage.json",cover|dict(inputs=signed|fingerprints([prop]),rows=[
        r|dict(parks=options[r["site"]]) if r["site"] in options else r for r in cover["rows"]]))
    print(json.dumps(dict(considered=sum(bool(r) for r in refs.values()),sites=list(options),poses=sum(map(len,options.values())),vetoes=vetoes)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    path=lambda s:Path(s).resolve()
    for key in ("campaign","snapshot","terrain","catalogue","lane-bank","offlane","output"):
        p.add_argument("--"+key,type=path,required=True)
    p.add_argument("--arm",type=path,action="append",required=True)
    p.add_argument("--exclude",action="append",default=[])
    p.add_argument("--parks",type=int,choices=range(1,5),default=2)
    p.add_argument("--limit-per-site",type=int,choices=range(12,193),default=96)
    run(p.parse_args())
