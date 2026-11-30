"""Nominate paired grasps and forward parks against measured arrival variation."""

import argparse
from collections import Counter
from dataclasses import replace
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .joint_stations import WOOD_BAND, footprint_rectangle, read, save
from .mobile_harvest_search import near_park, physical_park
from .mobile_map import Grid, blocked_segment
from .orchard_pose_transport import straight_legs
from .park_reach_search import Wood, model_pose, wheel_offset
from .terminal_view_plan import angle_sequence
from .terrain_replay import registered_mesh
from .wood_visibility import WoodVisibility, inspect_view


SCHEMA = "cross-stage-arrival-action-pairs-v1"
POLICIES = ("transport","camera","arm","nominal_joint","robust_joint")
PARKS_PER_TARGET = 2
RADIUS_M = .032
LEG_MIN_M = 1.35
MIN_PAIR_ANGLE = .16
ATLAS_POSITION_M = (.067,.062,.064)
ATLAS_DIRECTION = .58
NATIVE_TUNING_SCOPE = "V37 discovery orchard; not held-out performance"


def candidates(socket,old):
    yield from (r["park"] for r in old)
    # Invert the local view/reach grid; do not restrict turns to the old donor headings.
    for h in range(-180,180,12):
        yaw = math.radians(h)
        c,s = math.cos(yaw),math.sin(yaw)
        for x,y in itertools.product((.27,.34,.41,.48,.55,.62),(-.36,-.28,-.20,-.12,.12,.20,.28,.36)):
            yield [float(socket[0]-c*x+s*y),float(socket[1]-s*x-c*y),yaw]


def atlas(book, old):
    items = {x["site"]:x for x in book["sites"]}
    samples = []
    for r in old["records"]:
        found = r["selected"]
        if r["split"] not in ("train","diagnostic") or not found:
            continue
        socket = items[r["site"]]["socket_pose"]
        b = found["station"]["base"]
        up = Rotation.from_euler("xyz",socket[3:]).apply([0.,0.,1.])
        at = Rotation.from_quat(b[3:]).inv().apply(np.asarray(socket[:3])+up*.02-b[:3])
        # Give each atlas tree equal weight in the prototype population, not each repeat.
        for action in found["actions"]:
            samples.append(dict(tree=r["tree"],site=r["site"],contact=at.tolist(),
                                direction=action["approach_direction_in_base"],angle=action["angle"]))
    if len({r["tree"] for r in samples})<6:
        raise ValueError("At least six separate earlier atlas trees are required")
    return samples


def orientations(grasp,shoulder,stem,angles):
    n = grasp-shoulder
    n -= np.dot(n,stem)*stem
    nrm = np.linalg.norm(n)
    if nrm<1e-6:
        return None
    angle = np.asarray(angles)
    horizontal = Rotation.from_rotvec(angle[:,0,None]*stem).apply(n/nrm)
    return np.cos(angle[:,1,None])*horizontal+np.sin(angle[:,1,None])*stem


def clear_micro_corridors(occluders,grasp,directions,stem):
    """Estimate tool-side brush clearance; this is never a contact certificate."""
    shell = grasp-.141*directions
    lat = np.cross(directions,stem)
    lat /= np.linalg.norm(lat,axis=1,keepdims=True)
    offsets = np.stack((np.zeros_like(lat),.018*lat,-.018*lat,
                        np.broadcast_to(.019*stem,lat.shape)),axis=1)
    hit = occluders.occluded(grasp,(shell[:,None,:]+offsets).reshape(-1,3)).reshape(len(directions),-1)
    return 1.-hit.mean(axis=1)


def best_pair(scores,directions):
    """Require the same distinct two actions, rather than reselecting in each arrival."""
    values = np.asarray(scores,dtype=float)
    allowed = np.asarray(directions)@np.asarray(directions).T <= math.cos(MIN_PAIR_ANGLE)
    weakest = values.min(axis=0)
    pair_quality = np.minimum.outer(weakest,weakest)
    i,j = np.triu_indices(len(weakest),k=1)
    k = np.flatnonzero(allowed[i,j])
    if not len(k):
        return 0.,[]
    best = k[int(np.argmax(pair_quality[i[k],j[k]]))]
    return float(pair_quality[i[best],j[best]]),[int(i[best]),int(j[best])]


def optical_score(report):
    """Prefer an unobscured sample with actual border and range margin."""
    center=report["surface"][0]
    u,v=center["uv"]
    margin=float(np.clip(min(u,640-u,v,480-v)/90.,0.,1.))
    resolution=float(np.clip(.46/max(center["expected_z_m"],.05),0.,1.))
    return (report["visible"]/report["sampled"])*(.60+.40*margin)*resolution


class Judge:
    def __init__(self,samples,shoulder,wood,camera,fov):
        self.contact = np.array([r["contact"] for r in samples])
        self.direction = np.array([r["direction"] for r in samples])
        self.prior = [r["angle"] for r in samples]
        self.shoulder = np.asarray(shoulder)
        self.wood,self.camera,self.fov = wood,camera,fov

    def evaluate(self,target,stem,bases):
        grasp,center = target+.02*stem,target-RADIUS_M*stem
        rot = Rotation.from_quat(bases[0][3:])
        pos = rot.inv().apply(grasp-bases[0][:3])
        dpos = np.linalg.norm((self.contact-pos)/ATLAS_POSITION_M,axis=1)
        nearest = int(np.argmin(dpos))
        prior = self.prior[nearest]
        options = angle_sequence(prior)
        directions = orientations(pos,self.shoulder,rot.inv().apply(stem),options)
        if directions is None:
            return None
        world = rot.apply(directions)
        clearance = clear_micro_corridors(self.wood,grasp,world,stem)
        front,reachable = [],[]
        for base in bases:
            inverse = Rotation.from_quat(base[3:]).inv()
            g = inverse.apply(grasp-base[:3])
            estimate = np.linalg.norm((self.contact-g)/ATLAS_POSITION_M,axis=1)
            d = inverse.apply(world)
            orientation = np.linalg.norm(d[:,None,:]-self.direction[None,:,:],axis=-1)/ATLAS_DIRECTION
            r = np.exp(-.5*(estimate**2+orientation**2)).max(axis=1)*clearance
            dist = math.dist(g,self.shoulder)
            reachable.append(r if .15<dist<.59 else np.zeros_like(r))
            try:
                c = inspect_view(self.wood,base,self.camera,center,fov=self.fov)
                front.append(optical_score(c))
            except ValueError:
                front.append(0.)
        r=np.asarray(reachable)
        v=np.asarray(front)[:,None]
        joint,pair = best_pair(v*r,world)
        nominal,_ = best_pair((v*r)[:1],world)
        arm,_ = best_pair(r,world)
        return dict(scores=dict(transport=-float(dpos[nearest]),camera=float(v.min()),arm=arm,
                     nominal_joint=nominal,robust_joint=joint),baseline=prior,pair=pair,
                     expected_pair_vectors=world[pair].tolist(),vision_by_arrival=front)


def remaining_targets(cfg,nominations):
    if [r["tree"] for r in cfg["rows"]]!=[r["tree"] for r in nominations["rows"]]:
        raise ValueError("Mismatch with original untouched tree registry")
    for r in nominations["rows"]:
        eligible = [f for f in r["fruits"] if f["admissible_height"]]
        chosen = next((f for f in eligible if f["stations"]),eligible[0] if eligible else None)
        yield {k:r[k] for k in ("tree","stratum","previous_wrist_collection")}|dict(
             split="test",site=chosen["site"] if chosen else r["fruits"][0]["site"],
             inherited=chosen["stations"] if chosen else [],eligible=chosen is not None)


def measured_residuals(original):
    fitted = original["measured_arrivals"]
    if len(fitted)<4:
        raise ValueError("Do not claim robustness from a single recorded arrival")
    return [dict(tree=None,value=original["median_body_residual"])]+[
        dict(tree=int(t),value=np.median([p["residual"] for p in rows],axis=0).tolist())
        for t,rows in sorted(fitted.items(),key=lambda p:int(p[0]))]


def sample_parks(target,old,judge_for,terrain,grid,footprint,pad):
    socket = np.array(target["socket_pose"][:3])
    stem = Rotation.from_euler("xyz",target["socket_pose"][3:]).apply([0.,0.,1.])
    hull=footprint_rectangle(footprint,pad)
    wide=footprint_rectangle(footprint,pad,LEG_MIN_M,LEG_MIN_M)
    judge = judge_for(socket)
    visits,found=Counter(),[]
    seen=set()
    for pose in candidates(socket,old):
        key=tuple(round(float(v),3) for v in pose)
        if key in seen:
            continue
        seen.add(key)
        visits["commands"]+=1
        if not grid.covers_footprint(pose,wide):
            continue
        visits["clear_straight"]+=1
        try:
            bases = terrain(pose)
        except ValueError:
            visits["unsupported"]+=1
            continue
        nominal = bases[0]
        g = Rotation.from_quat(nominal[3:]).inv().apply(socket+.02*stem-nominal[:3])
        if not (.17<math.dist(g,judge.shoulder)<.58) or any(
                not grid.covers_footprint(physical_park(b),hull) for b in bases):
            continue
        info=judge.evaluate(socket,stem,bases)
        if info:
            found.append(info|dict(site=target["site"],park=pose,base=nominal,bases=bases))
    visits["scored"] = len(found)
    return found,visits


def nominate(v37,atlas_file,map_config,root):
    from orchard_data import PAPER_OVERVIEW_POSE
    from task_vla_wire import OVERVIEW_FOV
    from .chain_sweep import shoulder_in_base

    paths = [v37/"native_census"/n for n in ("census.json","nominations.json")]
    orig,reg,old,mp = map(read,(*paths,atlas_file,map_config))
    require_hashes(orig["inputs"]|reg["inputs"]|old["inputs"])
    p = Path(orig["catalogue"])
    book = read(p)
    require_hashes(book["fingerprints"])
    source = Path(book["source"])
    wood_path = Path(book["wood_cache"])
    wood = Wood(read(wood_path))
    mesh = wood.vertices[wood.triangles]
    points = {r["site"]:r for r in book["sites"]}
    land,ground,wheels = registered_mesh(source/"world.sdf",source/"vehicle.sdf")
    offset=wheel_offset(source/"vehicle.sdf")
    original=Grid.read(Path(mp["full_map"]))
    require_hashes({str(original.path):mp["map_yaml_sha256"],str(original.image_path):mp["map_image_sha256"]})
    grid = replace(original,pixels=original.collision_projection(wood.vertices,wood.triangles,WOOD_BAND)[0])
    footprint,pad = orig["footprint"],orig["padding_m"]
    hull = footprint_rectangle(footprint,pad)
    residuals = measured_residuals(orig)
    samples = atlas(book,old)
    cam = [*PAPER_OVERVIEW_POSE[:3],*Rotation.from_euler("xyz",PAPER_OVERVIEW_POSE[3:]).as_quat()]
    shoulder = shoulder_in_base(source/"vehicle.urdf")

    def judge_for(socket):
        keep=np.all(wood.hi>=socket-[1.4,1.4,.45],axis=1)&np.all(wood.lo<=socket+[1.4,1.4,1.15],axis=1)
        return Judge(samples,shoulder,WoodVisibility(mesh[keep]),cam,OVERVIEW_FOV)

    root.mkdir(exist_ok=False,parents=True)
    crops=root/"crops"
    crops.mkdir()
    case = root/"design.json"
    targets = list(remaining_targets(orig,reg))
    signed = orig["inputs"]|book["fingerprints"]|fingerprints([
         Path(__file__),*paths,atlas_file,map_config,p,land,wood_path,original.path,original.image_path])
    design=dict(schema=SCHEMA,inputs=signed,catalogue=str(p),targets=targets,residuals=residuals,
                atlas=samples,policies=POLICIES,park_budget=PARKS_PER_TARGET,scope=NATIVE_TUNING_SCOPE,
                checkpoints=orig["checkpoints"],terminal_head=orig["terminal_head"],padding_m=pad,
                radius_m=orig["radius_m"],footprint=footprint)
    save(case,design)
    signed |= fingerprints([case])
    rows=[]
    terrain=lambda pose:[model_pose(ground,wheels,offset,pose,r["value"]) for r in residuals]
    for t in targets:
        tree=t["tree"]
        scored,counts = sample_parks(points[t["site"]],t["inherited"],judge_for,terrain,grid,footprint,pad) if t["eligible"] else ([],{})
        cache,names = {},{}
        selected,route_veto = {},0
        for policy in POLICIES:
            parks=[]
            for info in sorted(scored,key=lambda q:(-q["scores"][policy],q["park"])):
                pose=info["park"]
                if any(near_park(pose,x["park"]) for x in parks):
                    continue
                key=tuple(pose)
                if key not in cache:
                    road=straight_legs(grid,footprint,pad,pose)
                    if not road:
                        cache[key]=None
                        continue
                    park_id = f"t{tree:03d}_{len(cache):03d}"
                    extent=[road["ingress"]["selected"]["path"][0],pose,road["egress"]["selected"]["path"][-1]]
                    local=Grid.read(Path(original.crop_route(extent,crops/park_id)["research_yaml"]))
                    pixels,_=local.collision_projection(wood.vertices,wood.triangles,WOOD_BAND)
                    pixels.save(local.image_path)
                    local=replace(local,pixels=pixels)
                    signed |= fingerprints([local.path,local.image_path])
                    veto={name:blocked_segment(local,leg["selected"]["path"],hull) for name,leg in road.items()}
                    route_veto+=any(p is not None for p in veto.values())
                    cache[key]=None if any(p is not None for p in veto.values()) else info|road|dict(
                          id=park_id,route_proof=veto,route_map=str(local.path))
                if cache[key] is not None:
                    row=cache[key]
                    names[row["id"]]=row
                    parks.append(row)
                if len(parks)==PARKS_PER_TARGET:
                    break
            selected[policy]=[r["id"] for r in parks]
        rows.append({k:t[k] for k in ("tree","site","split","stratum","previous_wrist_collection")}|
                    dict(parks=names,selected=selected,geometry_counts=counts,exact_veto=route_veto))
        print(json.dumps(dict(tree=tree,site=t["site"],scored=len(scored),unique=len(names),
                              per_mode={m:len(v) for m,v in selected.items()})),flush=True)
    save(root/"nominations.json",design|dict(inputs=signed,rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for param in ("v37","atlas","map","root"):
        p.add_argument("--"+param,type=lambda v:Path(v).resolve(),required=True)
    a=p.parse_args()
    nominate(a.v37,a.atlas,a.map,a.root)
