"""Freeze a tree-disjoint orchard cohort and screen native parking geometry."""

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
from .catalog import file_hash, near_pose
from .fruit_target import (FAR_SHOULDER_M, LITE6_SHOULDER, NEAR_SHOULDER_M,
                           PAIR_MIN_METRES, PAIR_MIN_PIXELS, RADIAL_APPLE_M)
from .joint_routes import arc, leg
from .joint_stations import HEIGHT_BAND, LEG_M, WOOD_BAND, digest, footprint_rectangle, ranked_stops, read, save
from .mobile_map import Grid
from .park_reach_search import Wood, model_pose, wheel_offset
from .terrain_replay import registered_mesh
from .wood_visibility import WoodVisibility, camera_to_world, inspect_view


SCHEMA = "tree-disjoint-orchard-mobile-v1"
SEED = 20261121
MIN_VISIBLE = 17  # Surface samples out of 25; a partially visible third fruit is ambiguity, not a negative.
AMBIGUOUS_VISIBLE = 5
STOPS_PER_FRUIT = 32
ARM_PROPOSALS_PER_TREE = 3


def parameters(args):
    cat, previous, chain, stem, splitter, corpus, old_pair = (read(x) for x in (
        args.catalogue,args.vla_plan,args.chain,args.stem_plan,args.terrain,args.detector,args.prior_survey))
    cat_sha = file_hash(args.catalogue)
    if (chain["catalog_sha256"]!=cat_sha or splitter["catalogue_sha256"]!=cat_sha or
            corpus["provenance"]["catalog_sha256"]!=cat_sha or Path(stem["catalogue"]) != args.catalogue):
        raise ValueError("Use cohort sources tied to this original orchard")
    require_hashes(cat["fingerprints"]|previous["inputs"]|stem["inputs"]|splitter["inputs"])
    sites = {s["site"]:s for s in cat["sites"]}
    local_vla = {r["tree"] for group in ("train","old_train","calibration","live","source_selection","outcomes")
                 for r in previous[group]}
    for x in previous["old_cal"]:
        with np.load(x,allow_pickle=False) as f:
            local_vla.add(sites[f["selected_site" if "selected_site" in f.files else "selected"].item()]["tree"])
    detector = {t for fold in ("train","validation") for row in corpus["scenes"][fold] for t in row["labelled_trees"]}
    historic = {row["tree"] for row in old_pair["records"]} | {137,201,216,225,227}
    lineage = dict(detector=detector,local_vla=local_vla,arm_ranker={r["tree"] for r in chain["jobs"]},
                   stem={t for group in stem["groups"].values() for t in group}, prior_pair_and_mobile=historic)
    return cat, splitter, lineage


def freeze(args):
    cat, _, lineage = parameters(args)
    excluded = set.union(*lineage.values())
    by_tree = defaultdict(list)
    for s in cat["sites"]:
        if s["tree"] not in excluded and HEIGHT_BAND[0] <= s["socket_pose"][2] <= HEIGHT_BAND[1]:
            by_tree[s["tree"]].append(s["site"])
    trees = sorted(by_tree,key=lambda t:digest(SEED,"v25-tree",t))[:args.trees]
    if len(trees)!=args.trees:
        raise ValueError("Not enough independently reserved trees")
    inputs = fingerprints([Path(__file__),*map(lambda name:getattr(args,name),
                         ("catalogue","vla_plan","chain","stem_plan","terrain","detector","prior_survey","map_protocol"))])
    args.output.mkdir(parents=True,exist_ok=False)
    save(args.output/"roster.json",dict(schema=SCHEMA,inputs=inputs,catalogue=str(args.catalogue),
         terrain=str(args.terrain),map_protocol=str(args.map_protocol),seed=SEED,
         lineage={k:sorted(t) for k,t in lineage.items()},eligible_tree_count=len(by_tree),
         trials=[dict(tree=t,sites=sorted(by_tree[t]),rank=i) for i,t in enumerate(trees)],
         scope="Registered before new screening. Staged selection uses geometry only, not observed harvest outcomes."))
    print(json.dumps(dict(eligible_trees=len(by_tree),registered=trees)),flush=True)


def visible_group(wood, base, camera, nearby):
    eye, rotation = camera_to_world(base,camera)
    inverse = Rotation.from_quat(base[3:]).inv()
    eligible = []
    for s,p in nearby:
        local = inverse.apply(p-base[:3])
        if local[2]<=.22 or not NEAR_SHOULDER_M<=math.dist(local,LITE6_SHOULDER)<=FAR_SHOULDER_M:
            continue
        optical = rotation.inv().apply(p-eye)
        if optical[0]<.055 or abs(optical[1])>.75*optical[0]+.04 or abs(optical[2])>.56*optical[0]+.04:
            continue
        evidence = inspect_view(wood,base,camera,p)
        n = evidence["visible"]
        if n>=AMBIGUOUS_VISIBLE:
            eligible.append(dict(site=s["site"],tree=s["tree"],uv=evidence["surface"][0]["uv"],visible=n,
                                 distance_to_shoulder_m=math.dist(local,LITE6_SHOULDER),xyz=p.tolist()))
    return sorted(eligible,key=lambda r:r["uv"][0])


def eligible_views(groups, target, excluded):
    if not groups or not 1<=len(groups[0])<=2:
        return None
    names = [x["site"] for x in groups[0]]
    if target not in names:
        return None
    for group in groups:
        if [r["site"] for r in group]!=names or any(r["tree"] in excluded or r["visible"]<MIN_VISIBLE for r in group):
            return None
        if len(group)==2 and (group[1]["uv"][0]-group[0]["uv"][0]<2*PAIR_MIN_PIXELS or
                              math.dist(group[0]["xyz"],group[1]["xyz"])<PAIR_MIN_METRES):
            return None
    index = names.index(target)
    return (dict(context_site=names[1-index],side=("left","right")[index],views=groups) if len(names)==2
            else dict(context_site=None,side=None,views=groups))


def straight_path(park, sign, step):
    n = math.ceil(LEG_M/step)
    points = [arc(park,0.,sign*i*LEG_M/n) for i in range(n+1)]
    return dict(arc_length_m=LEG_M,curvature_m_inv=0.,path=points if sign>0 else points[::-1],
                adjacent_curvatures_clear=None)


def screen_roads(grid, footprint, padding, park, radius):
    hull = footprint_rectangle(footprint,padding)
    chosen = {}
    for name, sign in (("ingress",-1),("egress",1)):
        strip = footprint_rectangle(footprint,padding,ingress=LEG_M if sign<0 else 0.,egress=LEG_M if sign>0 else 0.)
        if grid.covers_footprint(park,strip):
            part = straight_path(park,sign,min(.025,.5*grid.config["resolution"]))
        else:
            result = leg(grid,hull,park,radius,sign)["selected"]
            if result is None or not result["adjacent_curvatures_clear"]:
                return None
            part = result
        chosen[name] = dict(selected=part)
    return chosen


def screen(root):
    frozen = root/"roster.json"
    cfg = read(frozen)
    require_hashes(cfg["inputs"])
    cat, terrain, map_cfg = (read(Path(cfg[n])) for n in ("catalogue","terrain","map_protocol"))
    source = Path(cat["source"])
    raster = Grid.read(Path(map_cfg["full_map"]))
    require_hashes(cat["fingerprints"]|{str(raster.path):map_cfg["map_yaml_sha256"],str(raster.image_path):map_cfg["map_image_sha256"]})
    raster.verify_parent(Grid.read(source/"rdk/map.yaml"))
    native_planner = yaml.safe_load((source/"rdk/nav2.yaml").read_text())["planner_server"]["ros__parameters"]["GridBased"]
    if native_planner["motion_model_for_search"]!="DUBIN":
        raise ValueError("Unexpected native motion model")
    radius = native_planner["minimum_turning_radius"]
    wood_path = Path(cat["wood_cache"])
    mesh = read(wood_path)
    grid = replace(raster,pixels=raster.collision_projection(mesh["vertices_in_world"],mesh["triangles"],WOOD_BAND)[0])
    forest = Wood(mesh)
    mesh_path,ground,wheels = registered_mesh(source/"world.sdf",source/"vehicle.sdf")
    wheel = wheel_offset(source/"vehicle.sdf")
    residuals = [terrain["calibration"],*terrain["perturbations"]]
    mounting = cat["camera_in_base"]
    camera = [*mounting[:3],*Rotation.from_euler("xyz",mounting[3:]).as_quat()]
    footprint,padding = map_cfg["footprint"],map_cfg["padding_m"]
    hull = footprint_rectangle(footprint,padding)
    targets = {s["site"]:s for s in cat["sites"]}
    xyz = np.array([s["socket_pose"][:3] for s in cat["sites"]])-[0.,0.,RADIAL_APPLE_M]
    excluded = set.union(*(set(t) for t in cfg["lineage"].values()))
    records = []
    for job in cfg["trials"]:
        counts, possibilities = Counter(), []
        for name in job["sites"]:
            site = targets[name]
            tip = site["socket_pose"][:3]
            v,f = forest.near(tip)
            local_wood = WoodVisibility(v[f])
            nearby = [(cat["sites"][i],xyz[i]) for i in np.flatnonzero(np.linalg.norm(xyz-np.asarray(tip),axis=1)<1.1)]
            rows,_ = ranked_stops(site,grid,footprint)
            shortlisted = rows[:STOPS_PER_FRUIT//2]+[r for r in rows if r["route_clear"]][:STOPS_PER_FRUIT//2]
            seen = set()
            for proposal in shortlisted:
                park = proposal["park"]
                if tuple(park) in seen:
                    continue
                seen.add(tuple(park))
                counts["checked_depth_geometry"]+=1
                bases = [model_pose(ground,wheels,wheel,park,b) for b in residuals]
                if not all(grid.covers_footprint([*b[:2],Rotation.from_quat(b[3:]).as_euler("xyz")[2]],hull) for b in bases):
                    counts["terrain_footprint_reject"]+=1
                    continue
                views = eligible_views([visible_group(local_wood,b,camera,nearby) for b in bases],name,excluded)
                if views is None:
                    counts["view_reject"]+=1
                    continue
                roads = screen_roads(grid,footprint,padding,park,radius)
                if roads is None:
                    counts["road_reject"]+=1
                    continue
                counts["eligible"]+=1
                rank = (views["side"] is None, sum(abs(d["selected"]["curvature_m_inv"]) for d in roads.values()),
                        proposal["priority"],name,*park)
                possibilities.append(dict(site=name,tree=job["tree"],park=park,bases=bases,view=views,
                                           rank=rank,**roads))
        selected = []
        for item in sorted(possibilities,key=lambda r:r["rank"]):
            if not any(near_pose(item["park"],old["park"]) for old in selected):
                selected.append(item)
            if len(selected)==ARM_PROPOSALS_PER_TREE:
                break
        records.append(job|dict(counts=dict(counts),proposals=selected))
        print(json.dumps(dict(tree=job["tree"],counts=counts,shortlisted=[r["site"] for r in selected])),flush=True)
    seal = fingerprints([frozen,raster.path,raster.image_path,wood_path,mesh_path,source/"vehicle.sdf",source/"rdk/nav2.yaml",
                         Path(__file__).with_name("wood_visibility.py"),Path(__file__).with_name("joint_routes.py")])
    save(root/"geometry.json",dict(schema=SCHEMA,inputs=seal,catalogue=cfg["catalogue"],radius_m=radius,
                                    padding_m=padding,arm_angles=terrain["angles"],records=records))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action",required=True)
    seal = subs.add_parser("freeze")
    for name in ("catalogue","vla-plan","chain","stem-plan","terrain","detector","prior-survey","map-protocol","output"):
        seal.add_argument("--"+name,type=lambda x:Path(x).resolve(),required=True)
    seal.add_argument("--trees",type=int,default=24,choices=range(1,41))
    view = subs.add_parser("screen")
    view.add_argument("--output",type=lambda x:Path(x).resolve(),required=True)
    a = p.parse_args()
    freeze(a) if a.action=="freeze" else screen(a.output)


if __name__=="__main__":
    main()
