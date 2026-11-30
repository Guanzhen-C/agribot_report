"""Account for each original fruit at the fixed route and nearby in-aisle parks."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_route import SCHEMA as INVENTORY
from .joint_stations import read, save
from .mobile_map import Grid


SCHEMA = "stock-orchard-route-fruit-coverage-v1"
LATERAL = (0., -.15, .15, -.30, .30, -.45, .45, -.60, .60, -.75, .75, -.90, .90)
UPPER_ALLOWANCE = .105


def arm_envelope(config):
    nodes = yaml.safe_load(config.read_text()).values()
    description, = {v["ros__parameters"]["robot_description"] for v in nodes
                    if "robot_description" in v.get("ros__parameters",{})}
    model = ET.fromstring(description)
    by_child = {e.find("child").get("link"):e for e in model.findall("joint")}
    tip = "manipulator_tcp"
    distances, chain = [], []
    while tip!="base_link":
        joint = by_child[tip]
        origin = joint.find("origin")
        translation = np.asarray(list(map(float,origin.get("xyz","0 0 0").split())))
        angles = list(map(float,origin.get("rpy","0 0 0").split()))
        chain.append((joint.get("type"),translation,angles))
        tip = joint.find("parent").get("link")
    pivot, attitude = np.zeros(3),Rotation.identity()
    rotary = False
    for mode,translation,angles in reversed(chain):
        if mode not in ("fixed","revolute","continuous"):
            raise ValueError("The bound applies to the original rotary arm and fixed tool")
        if rotary:
            distances.append(float(np.linalg.norm(translation)))
        else:
            pivot += attitude.apply(translation)
            attitude *= Rotation.from_euler("xyz",angles)
            rotary = mode!="fixed"
    if not rotary or not distances:
        raise ValueError("Could not isolate the rotary part of the original arm")
    return pivot, sum(distances)


def lateral_parks(center, offsets=LATERAL):
    poses = np.repeat(np.asarray(center,dtype=float),len(offsets),axis=0)
    offset = np.tile(offsets,len(center))
    poses[:,1] -= offset*np.sin(poses[:,3])
    poses[:,2] += offset*np.cos(poses[:,3])
    return poses, offset


def ranked_alternatives(indices, parks, off, target, planar_pivot, stretch, maximum=8):
    if not len(indices):
        return []
    dx,dy = (target[:2]-parks[indices,1:3]).T
    c,s = np.cos(parks[indices,3]),np.sin(parks[indices,3])
    x,y = c*dx+s*dy,-s*dx+c*dy
    radius = np.linalg.norm(np.column_stack((x,y))-planar_pivot,axis=1)
    # Prefer a comfortably reachable stance and a small deviation from lane centre.
    cost = np.abs(radius-.66*stretch)+.18*np.abs(off[indices])+.13*np.maximum(.18-x,0.)
    selected = []
    for k in np.argsort(cost,kind="stable"):
        ix = int(indices[k])
        arc,a,b,yaw = map(float,parks[ix])
        if any(abs(row["arc_m"]-arc)<.12 and math.dist(row["pose"][:2],[a,b])<.16 and
               abs(math.remainder(row["pose"][2]-yaw,math.tau))<.15 for row in selected):
            continue
        selected.append(dict(arc_m=arc,pose=[a,b,yaw],lateral_m=float(off[ix]),
                             horizontal_shoulder_distance_m=float(radius[k]),sample_index=ix))
        if len(selected)>=maximum:
            break
    return selected


def build(root, destination):
    fixed, original = root/"fixed_route.json",root/"route_fruit_inventory.json"
    inv, route = read(original),read(fixed)
    require_hashes(inv["inputs"]|route["inputs"])
    if inv["schema"]!=INVENTORY or len(inv["anchors"])!=23:
        raise ValueError("Coverage must refer to the original complete route")
    source = Path(route["source"])
    arm_file,nav_file = source/"rdk/arm_moveit.yaml",source/"rdk/nav2.yaml"
    pivot, stretch = arm_envelope(arm_file)
    grid = Grid.read(Path(route["map"]))
    costmap = yaml.safe_load(nav_file.read_text())["local_costmap"]["local_costmap"]["ros__parameters"]
    footprint = json.loads(costmap["footprint"])
    poses,off = lateral_parks(inv["samples"])
    c,s = np.cos(poses[:,3]),np.sin(poses[:,3])
    shoulders = poses[:,1:3]+np.column_stack((c*pivot[0]-s*pivot[1],s*pivot[0]+c*pivot[1]))
    reach = cKDTree(shoulders)
    raw = [np.asarray(x,dtype=int) for x in reach.query_ball_point([row["socket_pose"][:2] for row in inv["rows"]],
                                                                  stretch+UPPER_ALLOWANCE,return_sorted=True)]
    needed = np.unique(np.concatenate(raw))
    free = np.zeros(len(poses),dtype=bool)
    for i in needed:
        free[i] = grid.covers_footprint(poses[i,1:],footprint)
    rows = []
    for item,potential in zip(inv["rows"],raw,strict=True):
        viable = potential[free[potential]]
        candidates = ranked_alternatives(viable,poses,off,item["socket_pose"],pivot[:2],stretch)
        state = ("requires_motion_visibility_and_ik" if candidates else
                 "no_clear_sampled_park" if len(potential) else "outside_sampled_parking_envelope")
        rows.append(dict(site=item["site"],tree=item["tree"],socket_pose=item["socket_pose"],state=state,
             sampled_reach=len(potential),sampled_clear=len(viable),parks=candidates))
    summary = dict(original_apples=len(rows),candidate_parks_tested=len(needed),
                   parks_clear=int(free.sum()),states=dict(Counter(row["state"] for row in rows)))
    save(destination,dict(schema=SCHEMA,source=str(original),full_waypoints=inv["anchors"],
         inputs=inv["inputs"]|fingerprints([original,fixed,Path(__file__)]),rows=rows,summary=summary,
         scope="Finite original-map and conservative rotary-chain envelope only. Being in it is not physical "
               "reachability, and being outside the sampled poses is not proof of global impossibility.",
         pivot_in_base=pivot.tolist(),distal_length_m=stretch,allowance_m=UPPER_ALLOWANCE,lateral_offsets_m=LATERAL))
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--output",type=lambda s:Path(s).resolve(),required=True)
    args = p.parse_args()
    build(args.campaign,args.output)
