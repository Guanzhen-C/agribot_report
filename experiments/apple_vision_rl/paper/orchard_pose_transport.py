"""Freeze new native orchard trees and transport mechanically useful body poses to them."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .fruit_target import LITE6_SHOULDER
from .joint_routes import arc
from .joint_stations import WOOD_BAND, digest, footprint_rectangle, read, save
from .mobile_harvest_search import near_park, physical_park, view_envelope
from .mobile_map import Grid
from .terminal_view_plan import SCHEMA as OPTICAL_PLAN


SCHEMA="native-fixed-fruit-transported-stations-v1"
SEED=2026112133
SITES_PER_STRATUM=24
STATIONS=7
STRATA=("not_in_detector_labels","detector_only")
YAW_STEPS=(-26,-18,-10,-4,4,10,18,26)
RAIL_LENGTH=(1.65,1.50,1.35)
JITTERS=((0.,0.),(.028,0.),(-.028,0.),(0.,.027),(0.,-.027))


def slots(eligible,enrolled,name):
    return sorted(eligible,key=lambda t:(t in enrolled,digest(SEED,name,t)))[:SITES_PER_STRATUM]


def choose_targets(cat,broad,prior_paths):
    e=broad["exposure"]
    forbidden=set().union(*(set(e[k]) for k in ("local_vla","arm_ranker","stem","prior_pair_and_mobile")))
    for path,key in prior_paths:
        forbidden.update(r["tree"] for r in read(path)[key])
    previous_wrist={r["tree"] for r in broad["trials"]}
    detector=set(e["detector_labels"])|set(e["detector"])
    eligible=defaultdict(list)
    for s in cat["sites"]:
        if s["tree"] not in forbidden and .54<=s["socket_pose"][2]<=.80 and s["site"].startswith("background_"):
            eligible[s["tree"]].append(s)
    rows=[]
    for code,stratum in enumerate(STRATA):
        proposed=[t for t in eligible if int(t in detector)==code]
        for idx,t in enumerate(slots(proposed,previous_wrist,stratum)):
            fruit=min(eligible[t],key=lambda r:(abs(r["socket_pose"][2]-.675),digest(SEED,"identity",r["site"])))
            fold=("test" if idx%3==0 else "calibration" if idx%7==5 else "train")
            rows.append(dict(tree=t,site=fruit["site"],split=fold,stratum=stratum,
                             previous_wrist_collection=t in previous_wrist))
    if len({r["tree"] for r in rows})!=len(rows) or not all(any(r["stratum"]==s for r in rows) for s in STRATA):
        raise ValueError("Insufficient disjoint native trees")
    return rows, sorted(forbidden)


def verified_templates(previous,catalogue):
    items={r["site"]:r for r in catalogue["sites"]}
    donors=[]
    for r in previous["records"]:
        if r["split"] not in ("train","diagnostic") or not r["selected"] or len(r["selected"]["actions"])<2:
            continue
        s=r["selected"]
        world=np.asarray(items[r["site"]]["socket_pose"][:3])
        base=s["station"]["base"]
        local=Rotation.from_quat(base[3:]).inv().apply(world-base[:3])
        donors.append(dict(tree=r["tree"],site=r["site"],socket_in_base=local.tolist(),
                           angle=s["actions"][0]["angle"],park=s["station"]["park"]))
    if len(donors)<6:
        raise ValueError("Transportation requires multiple earlier checked base configurations")
    return donors


def transported_parks(socket, templates):
    for donor in templates:
        rotated=np.asarray(donor["socket_in_base"][:2])
        for degree in YAW_STEPS:
            for flipped in (0,180):
                yaw=math.remainder(math.radians(degree+flipped),math.tau)
                rot=Rotation.from_euler("z",yaw)
                for dx,dy in JITTERS:
                    p=socket[:2]-rot.apply([rotated[0]+dx,rotated[1]+dy,0.])[:2]
                    yield [*p,yaw]


def straight_legs(grid, footprint, pad, pose):
    roads={}
    for name,sign in (("ingress",-1),("egress",1)):
        for distance in RAIL_LENGTH:
            bounds=footprint_rectangle(footprint,pad,ingress=distance if sign<0 else 0.,egress=distance if sign>0 else 0.)
            if grid.covers_footprint(pose,bounds):
                n=math.ceil(distance/min(.022,.5*grid.config["resolution"]))
                points=[arc(pose,0.,sign*i*distance/n) for i in range(n+1)]
                roads[name]=dict(selected=dict(path=points if sign>0 else points[::-1],curvature_m_inv=0.,
                              arc_length_m=distance,adjacent_curvatures_clear=None))
                break
        else:
            return None
    return roads


def stations(site,templates,grid,footprint,padding,terrain):
    hull=footprint_rectangle(footprint,padding)
    target=np.asarray(site["socket_pose"][:3])
    donors=np.array([q["socket_in_base"] for q in templates])
    found=[]
    stats=Counter()
    tried=set()
    for pose in transported_parks(target,templates):
        key=tuple(round(float(x),2) for x in pose)
        if key in tried:
            continue
        tried.add(key)
        if not grid.covers_footprint(pose,hull):
            continue
        stats["clear_stationary"]+=1
        try:
            base=terrain(pose)
        except ValueError:
            stats["terrain_rejected"]+=1
            continue
        if not grid.covers_footprint(physical_park(base),hull):
            stats["residual_footprint_rejected"]+=1
            continue
        local=Rotation.from_quat(base[3:]).inv().apply(target-base[:3])
        if not .22<math.dist(local+[0.,0.,.02],LITE6_SHOULDER)<.58 or not view_envelope(base,site):
            stats["view_or_shoulder_rejected"]+=1
            continue
        d=np.linalg.norm((donors-local)*[1.,1.,1.65],axis=1)
        preferred=int(np.argmin(d))
        score=float(d[preferred])
        found.append(dict(site=site["site"],park=pose,base=base,bases=[base],approach_prior_tree=templates[preferred]["tree"],
                          baseline=templates[preferred]["angle"],source="transported relative pose",distance=score))
    selected=[]
    for row in sorted(found,key=lambda q:(q["distance"],q["park"])):
        if any(near_park(row["park"],v["park"]) for v in selected):
            continue
        road=straight_legs(grid,footprint,padding,row["park"])
        if road is None:
            stats["straight_legs_rejected"]+=1
            continue
        selected.append(row|road)
        if len(selected)==STATIONS:
            break
    return selected,stats


def freeze(catalogue,broad_file,v25,v30,v31,v32,map_file,output):
    from .park_reach_search import model_pose,wheel_offset
    from .terrain_replay import registered_mesh

    cat,broad,mp=[read(f) for f in (catalogue,broad_file,map_file)]
    require_hashes(cat["fingerprints"]|broad["inputs"])
    if mp["catalog_sha256"]!=file_hash(catalogue) or broad["catalogue"]!=str(catalogue):
        raise ValueError("Body prior and route must use the registered world")
    history=[(v25/"roster.json","trials"),(v30/"roster.json","trials"),
             (v31/"registration.json","targets"),(v32/"protocol.json","rows")]
    rows,excluded=choose_targets(cat,broad,history)
    old=v32/"mechanics.json"
    donors=verified_templates(read(old),cat)
    source=Path(cat["source"])
    image=Grid.read(Path(mp["full_map"]))
    require_hashes({str(image.path):mp["map_yaml_sha256"],str(image.image_path):mp["map_image_sha256"]})
    image.verify_parent(Grid.read(source/"rdk/map.yaml"))
    wood=Path(cat["wood_cache"])
    forest=read(wood)
    grid=replace(image,pixels=image.collision_projection(forest["vertices_in_world"],forest["triangles"],WOOD_BAND)[0])
    residuals=read(v31/"registration.json")["body_profiles"]
    land,m,wheels=registered_mesh(source/"world.sdf",source/"vehicle.sdf")
    offset=wheel_offset(source/"vehicle.sdf")
    fit=lambda pose:model_pose(m,wheels,offset,pose,residuals[0]["residual"])
    cfg=source/"rdk/nav2.yaml"
    nav=yaml.safe_load(cfg.read_text())["planner_server"]["ros__parameters"]["GridBased"]
    if nav["motion_model_for_search"]!="DUBIN":
        raise ValueError("New trials require original forward Smac mode")
    output.mkdir(parents=True,exist_ok=False)
    p=output/"registration.json"
    inputs=fingerprints([Path(__file__),catalogue,broad_file,map_file,old,wood,land,cfg,image.path,image.image_path,
                         *(x for x,_ in history)])
    save(p,dict(schema=SCHEMA,inputs=inputs,catalogue=str(catalogue),targets=rows,excluded=excluded,seed=SEED,
         padding_m=mp["padding_m"],footprint=mp["footprint"],radius_m=nav["minimum_turning_radius"],
         templates=donors,scope="One native target per fixed tree; new optical fitting splits. All source geometry unchanged. "
             "Use one terrain profile for nomination only. MoveIt and the actual stop must recheck before motion."))
    index={s["site"]:s for s in cat["sites"]}
    results=[]
    for row in rows:
        options,counts=stations(index[row["site"]],donors,grid,mp["footprint"],mp["padding_m"],fit)
        results.append(row|dict(stations=options,geometry_counts=counts))
        print(json.dumps(dict(tree=row["tree"],split=row["split"],n=len(options),**counts)),flush=True)
    save(output/"protocol.json",dict(schema=OPTICAL_PLAN,inputs=inputs|fingerprints([p]),catalogue=str(catalogue),
         rows=results,scope="New fixed cohort and mechanically informed pose nomination; no rendered outcomes used."))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("catalogue","broad","v25","v30","v31","v32","map","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    a=p.parse_args()
    freeze(a.catalogue,a.broad,a.v25,a.v30,a.v31,a.v32,a.map,a.output)


if __name__=="__main__":
    main()
