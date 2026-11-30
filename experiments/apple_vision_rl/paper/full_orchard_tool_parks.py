"""Plan from a stem's sampled clear tool direction back to a stock route stop."""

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

from .anchored_reach import planning_session, transport_angle
from .approach_capture import fingerprints, require_hashes
from .full_orchard_arm_preflight import SCHEMA as ARM, local_fruit
from .full_orchard_axial_capture import DEFAULT_M, STAGE_PASS, inside_stem
from .full_orchard_clearance_retarget import identity, project
from .full_orchard_ground_parks import HELD_LIMITS, SCHEMA as GROUND, admissible, predicted_states
from .full_orchard_grouped_parks import round_interleave
from .full_orchard_offlane_recovery import MAX_ROUTE_OFFSET_M
from .full_orchard_rolling_campaign import FAILURES, same_park
from .full_orchard_teacher_hints import past_evidence
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid
from .orchard_tool_clearance import SCHEMA as TOOL, approach_frames
from .park_reach_search import Wood, local_xy, wheel_offset
from .terrain_replay import registered_mesh


SHOULDER_DISTANCES = (.30,.39,.49,.57)
BEARING_OFFSET = (0.,-.35,.35,-.65,.65)
HEADINGS = (0.,-.14,.14)


def shoulder_command(goal, bearing, distance, desired_yaw, pivot, residual):
    yaw=math.remainder(desired_yaw-residual[5],math.tau)
    shoulder=np.asarray(goal[:2])-distance*np.array([math.cos(bearing),math.sin(bearing)])
    center=shoulder-local_xy(pivot[:2],desired_yaw)-local_xy(residual[:2],yaw)
    return [*center.tolist(),yaw]


def register(a):
    root=a.campaign
    fixed,inv_f,cover_f=root/"fixed_route.json",root/"route_fruit_inventory.json",root/"stow_ranked_candidate_queue/preferred_coverage.json"
    atlas,route,inv,cover,cal,cat,snap,ready=map(read,(a.atlas,fixed,inv_f,cover_f,a.terrain,a.catalogue,a.snapshot,a.frontier))
    ledger=Path(snap["ledger"])
    data=read(ledger)
    ids=lambda rows: {x["site"]:(x["tree"],x["socket_pose"]) for x in rows}
    if (atlas["schema"]!=TOOL or cal["schema"]!=GROUND or len(route["waypoints"])!=23 or
            [r["pose"] for r in inv["anchors"]]!=route["waypoints"] or inv["anchors"]!=cover["full_waypoints"] or
            ids(inv["rows"])!=ids(atlas["records"]) or ids(inv["rows"])!=ids(cat["sites"]) or
            ids(inv["rows"])!=ids(cover["rows"]) or ids(inv["rows"]).keys()!=data["sites"].keys() or
            atlas["world_source"]!=route["source"] or Path(cat["source"]).resolve()!=Path(route["source"]).resolve()):
        raise ValueError("The stock trees, fruit coordinates and ordered route must match")
    excluded={r["site"] for r in ready["rows"]} | {s for s,r in data["sites"].items() if r["full_route"]} | set(a.exclude)
    signed=fingerprints([a.atlas,fixed,inv_f,cover_f,a.terrain,a.catalogue,a.snapshot,a.frontier,ledger,Path(__file__)])
    for r in (atlas,route,inv,cover,cal,snap,data,ready):
        signed|=r["inputs"]
    visits,_,raw=past_evidence(list(map(Path,snap["runs"])),[])
    failed=defaultdict(list)
    for row in visits:
        if row["status"] in FAILURES:
            failed[row["site"]].append(row["park"]["pose"])
    signed|=raw|cat["fingerprints"]
    source=Path(route["source"])
    world,vehicle,nav=source/"world.sdf",source/"vehicle.sdf",source/"rdk/nav2.yaml"
    floor,mesh,wheels=registered_mesh(world,vehicle)
    gap=wheel_offset(vehicle)
    grid=Grid.read(Path(route["map"]))
    brush=Path(cat["wood_cache"])
    tree=read(brush)
    wood=replace(grid,pixels=grid.collision_projection(tree["vertices_in_world"],tree["triangles"],WOOD_BAND)[0])
    hull=json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    signed|=fingerprints([world,vehicle,nav,floor,brush,grid.path,grid.image_path])
    require_hashes(signed)
    residual,peak,side=np.array(cal["median"]),np.array(cal["heldout_peak"]),cal["bias"]["perturbation"]
    if side!=0 or any(peak[[2,3,4]]>HELD_LIMITS):
        raise ValueError("Use the passed original terrain and short-arrival calibration")
    samples=np.array(inv["samples"])
    index=cKDTree(samples[:,1:3])
    anchors=[r["arc_m"] for r in inv["anchors"]]
    reach,pivot=cover["distal_length_m"]+cover["allowance_m"],np.array(cover["pivot_in_base"])
    areas,blocked=defaultdict(list),Counter()
    for row in atlas["records"]:
        site=row["site"]
        if site in excluded or not row["candidates"]:
            continue
        centers,_,rays,stem=approach_frames(row["socket_pose"],row["candidates"])
        target=np.asarray(row["socket_pose"][:3])
        ids_at=index.query_ball_point(target[:2],MAX_ROUTE_OFFSET_M+reach+.35)
        families={}
        for i in sorted(ids_at,key=lambda i:np.linalg.norm(samples[i,1:3]-target[:2])):
            arc,_,_,yaw=samples[i]
            families.setdefault((int(arc//3),round(yaw/.22)),samples[i])
        options={}
        for (depth,az,el),center,ray in zip(row["candidates"],centers,rays,strict=True):
            direction=ray-ray.dot(stem)*stem
            bearing=math.atan2(direction[1],direction[0])
            for (arc,x,y,yaw), turn, lateral, distance in product(families.values(),HEADINGS,BEARING_OFFSET,SHOULDER_DISTANCES):
                q=shoulder_command(center,bearing+lateral,distance,yaw+turn,pivot,residual)
                delta=math.dist(q[:2],[x,y])
                if delta>MAX_ROUTE_OFFSET_M+.18:
                    continue
                ranking=.25*abs(distance-.39)+.12*abs(lateral)+.06*abs(turn)+.11*abs(el+.20)+.085*delta
                # Keep a few genuinely different depth/direction hypotheses, not one dense neighbourhood.
                key=(identity(q),round(depth,4),round(bearing,3),round(el,3))
                if key not in options or ranking<options[key][0]:
                    options[key]=(ranking,q,float(arc),float(depth),ray.tolist())
        parked=[]
        for score,q,arc,depth,ray in sorted(options.values(),key=lambda x:x[0])[:a.tries]:
            if any(same_park(q,other) for other in failed[site]):
                continue
            same=any(same_park(q,p["pose"]) and depth==p["depth_m"] and
                     float(np.dot(ray,p["direction_world"]))>.987 for p in parked)
            if same:
                continue
            where=project(samples,arc,q,anchors)
            if where is None:
                blocked["directed_route"]+=1
                continue
            try:
                nominal,expected,bounds=predicted_states(mesh,wheels,gap,q,residual)
            except ValueError:
                blocked["missing_support"]+=1
                continue
            grasp=target+depth*stem
            if admissible(q,[nominal,expected,bounds[side]],pivot,grasp,reach,peak,grid,wood,hull) is None:
                blocked["stock_wood_tilt_or_reach"]+=1
                continue
            parked.append(dict(arc_m=where[0],pose=q,route_offset_m=where[1],models=[nominal,expected,*bounds],
                            rank_cost=score,depth_m=depth,direction_world=ray))
            if len(parked)>=a.parks:
                break
        if parked:
            areas[int(parked[0]["arc_m"]//75)].append(dict(site=site,tree=row["tree"],atlas_parks=parked))
        else:
            blocked["no_stock_park_in_budget"]+=1
    for rows in areas.values():
        rows.sort(key=lambda r:(r["atlas_parks"][0]["rank_cost"],r["site"]))
    offers=list(round_interleave(areas))
    if not offers:
        raise ValueError("No untried stock parks were nominated from the tool samples")
    a.output.mkdir(parents=True,exist_ok=False)
    save(a.output/"ground_park_hypotheses.json",dict(schema=GROUND,inputs=signed,bias=cal["bias"],sites=[r["site"] for r in offers],
         rows=offers,scope="Finite stock geometric candidates from a tool-direction-first search, not arm certification."))
    print(json.dumps(dict(sites=len(offers),parks=sum(len(r["atlas_parks"]) for r in offers),blocked=blocked)),flush=True)


def inspect(a):
    ground,cat=map(read,(a.geometry,a.catalogue))
    if ground["schema"]!=GROUND or ground["bias"]["perturbation"]!=0:
        raise ValueError("Use the original directed geometry and same arrival bias")
    by_site={r["site"]:r for r in cat["sites"]}
    rows=ground["rows"][:a.limit]
    acts={r["site"] for r in rows}|{s for s in by_site if s.startswith("harvest_apple_")}
    wood=Path(cat["wood_cache"])
    pins=ground["inputs"]|cat["fingerprints"]|fingerprints([a.geometry,a.catalogue,wood,Path(__file__)])
    require_hashes(pins)
    forest=Wood(read(wood))
    a.output.mkdir(parents=True,exist_ok=False)
    results,standard,files=[],[],[]
    with planning_session(a.output,cat) as oracle:
        for row in rows:
            site=row["site"]
            length=by_site[site]["stem_m"]
            assert row["tree"]==by_site[site]["tree"]
            def configure(base,depth):
                xyz,faces=forest.near(base)
                oracle.configure(base,xyz,faces.tolist(),local_fruit(cat["sites"],site,base,acts),site)
                oracle.grasp=oracle.grasp+(depth-DEFAULT_M)*oracle.stem

            record,ordinary=[],[]
            for park in row["atlas_parks"]:
                nominal,expected,band,_=park["models"]
                depth=park["depth_m"]
                if not inside_stem(depth,length):
                    raise ValueError("Unsafe nominated depth")
                configure(expected,depth)
                az,el=transport_angle(park["direction_world"],expected,oracle.grasp,oracle.shoulder,oracle.stem)
                evidence=[]
                held=None
                for da,de in ((0.,0.),(-.10,0.),(.10,0.),(0.,-.08),(0.,.08)):
                    angle=[math.remainder(az+da,math.tau),el+de]
                    tried=[]
                    for i,base in enumerate((nominal,expected,band)):
                        configure(base,depth)
                        result=oracle.check(*angle)
                        tried.append(dict(base_index=i,base=base)|result)
                        if result["labels"]!=STAGE_PASS:
                            break
                    passed=len(tried)==3 and all(r["labels"]==STAGE_PASS for r in tried)
                    evidence.append(dict(depth_m=depth,angle=angle,stages=tried,passed=passed))
                    if passed:
                        held=evidence[-1]
                        break
                record.append(dict(site=site,park=park,checks=evidence))
                if depth==DEFAULT_M:
                    normal=dict(park=park,estimated_base=nominal,measurement_gap_m=park["route_offset_m"],terrain_based=True,
                        state="complete_chain_found" if held else "unresolved_common_approach",
                        checked=[dict(angle=h["angle"],nominal=h["stages"][0]) for h in evidence],perturbations_passing=int(bool(held)))
                    if held:
                        normal|=dict(angle=held["angle"],median_forecast=held["stages"][1],
                           perturbations=[held["stages"][2],dict(base=park["models"][3],labels=None)])
                    ordinary.append(normal)
                if held:
                    break
            selected=[r for r in record if any(t["passed"] for t in r["checks"])]
            closest=(selected or record)[0]
            results.append(closest)
            if ordinary:
                standard.append(dict(site=site,tree=row["tree"],parks=ordinary,
                    passing=[s for s in ordinary if s["state"]=="complete_chain_found"]))
            path=a.output/f"{site}.json"
            save(path,dict(results=record))
            files.append(path)
            print(json.dumps(dict(site=site,qualified=bool(selected),depth_m=closest["park"]["depth_m"])),flush=True)
    require_hashes(pins)
    signed=pins|fingerprints(files)
    save(a.output/"evidence.json",dict(inputs=signed,results=results,scope="Native triple checks of exact original mesh-guided stops."))
    save(a.output/"arm_preflight.json",dict(schema=ARM,inputs=signed,results=standard,actor_sites=sorted(acts),
         basis=GROUND,scope="Only native passes at the unmodified default depth. Use the axial capture recipe for other depths."))
    print(json.dumps(dict(checked=len(results),qualified=sum(any(c["passed"] for c in r["checks"]) for r in results))),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    prep,arm=sub.add_parser("prepare"),sub.add_parser("arm")
    for child,fields in ((prep,("campaign","atlas","terrain","catalogue","snapshot","frontier","output")),
                         (arm,("geometry","catalogue","output"))):
        for field in fields:
            child.add_argument("--"+field,type=lambda value:Path(value).resolve(),required=True)
    prep.add_argument("--tries",type=int,choices=range(8,81),default=42)
    prep.add_argument("--parks",type=int,choices=range(1,5),default=2)
    prep.add_argument("--exclude",action="append",default=[])
    arm.add_argument("--limit",type=int,choices=range(1,1025),default=30)
    a=p.parse_args()
    register(a) if a.mode=="prepare" else inspect(a)
