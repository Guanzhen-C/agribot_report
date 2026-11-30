"""Enroll native fruit and insert harvest stops on the original 23-waypoint orchard route."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .mobile_map import Grid


SCHEMA = "full-stock-orchard-harvest-inventory-v1"
SPACING_M = .05


def reach_screen(arm_config):
    """Use the triangle-inequality upper bound, not an optimistic IK model."""
    settings = yaml.safe_load(arm_config.read_text())
    descriptions = [node["ros__parameters"]["robot_description"] for node in settings.values()
                    if "robot_description" in node.get("ros__parameters", {})]
    if not descriptions or any(s!=descriptions[0] for s in descriptions):
        raise ValueError("Need the stock MoveIt manipulator URDF")
    model = ET.fromstring(descriptions[0])
    joints = {e.find("child").attrib["link"]:e for e in model.findall("joint")}
    link, seen, length = "manipulator_tcp", set(), 0.
    while link!="base_link":
        if link in seen or link not in joints:
            raise ValueError("The TCP does not have a unique chain to the chassis")
        seen.add(link)
        joint = joints[link]
        if joint.attrib["type"] not in ("fixed", "continuous", "revolute"):
            raise ValueError("The reach bound requires a rotary chain with fixed tool length")
        origin = joint.find("origin")
        xyz = list(map(float, origin.get("xyz", "0 0 0").split())) if origin is not None else [0., 0., 0.]
        if len(xyz)!=3 or not all(map(math.isfinite, xyz)):
            raise ValueError("An arm link has an invalid origin")
        length += math.hypot(*xyz)
        link = joint.find("parent").attrib["link"]
    # Keep 0.10 m for admissible parking error and fruit/stem-centre differences.
    return length, length+.10


def route_samples(path, spacing=SPACING_M):
    poses = np.asarray(path, dtype=float)
    if (poses.ndim!=2 or poses.shape[1]!=3 or len(poses)<2 or not np.isfinite(poses).all() or
            not math.isfinite(spacing) or spacing<=0):
        raise ValueError("Need a measured or native-planned XY/yaw path")
    arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(poses[:,:2], axis=0), axis=1))]
    if arc[-1]<=0.:
        raise ValueError("The orchard path is stationary")
    increments = np.r_[np.arange(0.,arc[-1],spacing),arc[-1]]
    span, indices = np.unique(arc,return_index=True)
    headings = np.unwrap(poses[:,2])[indices]
    values = np.column_stack((increments, *(np.interp(increments,span,poses[indices,i]) for i in (0,1)),
                              (np.interp(increments,span,headings)+np.pi)%(2*np.pi)-np.pi))
    return arc,values


def ordered_legs(anchors, stops):
    """Insert ordered harvest stops without dropping, moving or sorting fixed waypoints."""
    source, requests = list(anchors), list(stops)
    for rows in (source,requests):
        distances = [float(r["arc_m"]) for r in rows]
        if any(not math.isfinite(d) or d<0 for d in distances) or distances!=sorted(set(distances)):
            raise ValueError("Waypoints and requested stops must each keep strictly increasing route order")
    if not source or (requests and requests[-1]["arc_m"]>source[-1]["arc_m"]):
        raise ValueError("A harvest stop lies beyond the end of the fixed route")
    if (requests and requests[-1]["arc_m"]==source[-1]["arc_m"] and
            requests[-1]["pose"]!=source[-1]["pose"]):
        raise ValueError("A harvest at the terminal waypoint must keep its original goal pose")
    legs, cursor = [], 0
    for stop in requests:
        goals, passed = [], []
        while cursor<len(source) and source[cursor]["arc_m"]<=stop["arc_m"]:
            item = source[cursor]
            goals.append(item["pose"])
            passed.append(item["waypoint"])
            cursor += 1
        if not goals or goals[-1]!=stop["pose"]:
            goals.append(stop["pose"])
        legs.append(dict(goals=goals,passes=passed,harvest=stop))
    if cursor<len(source):
        legs.append(dict(goals=[r["pose"] for r in source[cursor:]],
                         passes=[r["waypoint"] for r in source[cursor:]],harvest=None))
    return legs


def inventory(campaign, catalogue_path):
    fixed, planned = (campaign/name for name in ("fixed_route.json", "planned_full_route.json"))
    route, proof = read(fixed), read(planned)
    require_hashes(route["inputs"]|proof["inputs"])
    order = list(range(1,24))
    if (route["schema"]!="stock-orchard-ordered-23-waypoints-v1" or not proof["passed"] or
            len(route["waypoints"])!=len(order) or [r["waypoint"] for r in proof["covered"]]!=order):
        raise ValueError("Bind this collection to the verified complete orchard route, not the three-point demo")
    catalogue = read(catalogue_path)
    require_hashes(catalogue["fingerprints"])
    if Path(catalogue["source"]).resolve()!=Path(route["source"]).resolve():
        raise ValueError("Fruit coordinates and route must use the same original orchard")
    source = Path(route["source"])
    nav_file, arm_file = (source/"rdk"/name for name in ("nav2.yaml","arm_moveit.yaml"))
    params = yaml.safe_load(nav_file.read_text())["local_costmap"]["local_costmap"]["ros__parameters"]
    footprint = json.loads(params["footprint"])
    chain, radius = reach_screen(arm_file)
    grid = Grid.read(Path(route["map"]))
    original_arc, samples = route_samples([route["pose"],*proof["path"]])
    anchors = [dict(waypoint=dest["waypoint"],pose=point,arc_m=float(original_arc[dest["index"]+1]))
               for dest,point in zip(proof["covered"],route["waypoints"],strict=True)]
    ordered_legs(anchors,[])
    samples = samples[samples[:,0]<=anchors[-1]["arc_m"]+1e-8]
    free = np.array([grid.covers_footprint(pose,footprint) for pose in samples[:,1:]],dtype=bool)
    rows, seen = [], set()
    for item in catalogue["sites"]:
        name = item["site"]
        if name in seen:
            raise ValueError("A physical apple appeared twice in the original catalogue")
        seen.add(name)
        distance = np.linalg.norm(samples[:,1:3]-np.asarray(item["socket_pose"][:2]),axis=1)
        within = distance<=radius
        candidates = np.flatnonzero(within & free)
        rows.append(dict(site=name,tree=item["tree"],socket_pose=item["socket_pose"],
             min_planned_xy_m=float(distance.min()),stop_indices=candidates.tolist(),
             state="eligible_for_qualification" if len(candidates) else
                   "no_clear_park" if np.any(within) else "outside_route_reach"))
    if len(rows)!=catalogue["counts"]["total"]:
        raise ValueError("This route inventory must account for every stock fruit identity")
    row_counts = dict(Counter(item["state"] for item in rows))
    eligible = [item for item in rows if item["stop_indices"]]
    summary = dict(original_waypoints=len(anchors),native_path_m=proof["length_m"],catalogued_apples=len(rows),
                   parked_candidate_states=row_counts,eligible_trees=len({item["tree"] for item in eligible}),
                   distinct_candidate_parks=len({s for item in eligible for s in item["stop_indices"]}),
                   reach_screen_m=radius)
    locked = route["inputs"]|proof["inputs"]|catalogue["fingerprints"]|fingerprints(
                       [planned,catalogue_path,nav_file,arm_file,Path(__file__)])
    save(campaign/"route_fruit_inventory.json",dict(schema=SCHEMA,inputs=locked,anchors=anchors,
          samples=samples.tolist(),sample_spacing_m=SPACING_M,tcp_chain_bound_m=chain,summary=summary,
          rows=rows,scope="Coarse enrollment on the original exact planner route, not visibility, IK, "
                          "actual parking, demonstration or harvest success. Keep all its refusals and unknowns."))
    print(json.dumps(summary),flush=True)


def harvest_pass(campaign, request_path, output):
    index_path = campaign/"route_fruit_inventory.json"
    spec, request = read(index_path), read(request_path)
    require_hashes(spec["inputs"])
    if spec["schema"]!=SCHEMA or not isinstance(request,list) or not request:
        raise ValueError("Provide one or more enrolled fruit and park assignments in the desired order")
    fruit = {r["site"]:r for r in spec["rows"]}
    stops, seen = [], set()
    for chosen in request:
        site, i = chosen["site"],chosen["stop_index"]
        if (site in seen or type(i) is not int or i not in fruit[site]["stop_indices"]):
            raise ValueError("Use original eligible fruit once per collection pass at a registered park")
        seen.add(site)
        arc,*pose = spec["samples"][i]
        if stops and stops[-1]["arc_m"]==arc:
            stops[-1]["sites"].append(site)
        else:
            stops.append(dict(arc_m=arc,pose=pose,sites=[site]))
    legs = ordered_legs(spec["anchors"],stops)
    save(output,dict(schema=SCHEMA,source=str(index_path),legs=legs,harvest_targets=len(seen),
                     fixed_waypoints=[i for leg in legs for i in leg["passes"]],
                     inputs=spec["inputs"]|fingerprints([index_path,request_path])))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("inventory","pass"))
    for arg in ("campaign","catalogue","request","output"):
        parser.add_argument("--"+arg,type=lambda name:Path(name).resolve(),required=arg=="campaign")
    a = parser.parse_args()
    if a.mode=="inventory":
        inventory(a.campaign,a.catalogue)
    else:
        harvest_pass(a.campaign,a.request,a.output)
