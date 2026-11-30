"""Register a forward ingress/egress trial at a terrain-screened harvest pose."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .approach_capture import SCREEN_SCHEMA, fingerprints, require_hashes
from .approach_mobile_roster import measured_xyz_yaw
from .catalog import file_hash, projection
from .fruit_target import (FAR_SHOULDER_M, LITE6_SHOULDER, NEAR_SHOULDER_M,
                           PAIR_MIN_METRES, PAIR_MIN_PIXELS, RADIAL_APPLE_M)
from .joint_stations import LEG_M, WOOD_BAND, footprint_rectangle, read, save
from .mobile_map import Grid


SCHEMA = "terrain-view-forward-joint-route-v1"
CURVATURE_STEPS = 16
CURVATURE_FRACTION = .89


def arc(pose, curvature, distance):
    x, y, yaw = pose
    half = .5*curvature*distance
    scale = distance if abs(half) < 1e-9 else distance*math.sin(half)/half
    mid = yaw+half
    return [x+scale*math.cos(mid), y+scale*math.sin(mid), math.remainder(yaw+2.*half, math.tau)]


def leg(grid, hull, park, radius, sign, length=LEG_M):
    if sign not in (-1, 1) or not math.isfinite(radius) or radius <= 0. or not 1. <= length <= 2.:
        raise ValueError("Invalid forward precision leg geometry")
    corners = max(math.hypot(x,y) for x,y in hull)
    cap = CURVATURE_FRACTION/radius
    spacing = min(.025, .5*grid.config["resolution"])/(1.+cap*corners)
    count = math.ceil(length/spacing)
    options, clear = [], {}
    for i in range(-CURVATURE_STEPS, CURVATURE_STEPS+1):
        k = cap*i/CURVATURE_STEPS
        path = [arc(park, k, sign*length*j/count) for j in range(count+1)]
        blocked = next((p for p in path if not grid.covers_footprint(p, hull)), None)
        options.append(dict(curvature_m_inv=k, first_blocked_pose=blocked))
        if blocked is None and math.dist(path[0][:2], path[-1][:2]) >= 1.:
            # Negative integration finds the start pose; traversal still drives forward.
            clear[i] = path if sign == 1 else path[::-1]
    robust = [j for j in clear if j-1 in clear and j+1 in clear]
    chosen = min(robust or list(clear), key=lambda j: (abs(j), j), default=None)
    selected = None if chosen is None else dict(curvature_m_inv=cap*chosen/CURVATURE_STEPS,
                 adjacent_curvatures_clear=chosen in robust, arc_length_m=length, path=clear[chosen])
    return dict(selected=selected, options=options, maximum_sample_spacing_m=spacing)


def geometric_pair(target, sites, bases):
    """Approximate coexistence in a native camera, not a detector or occlusion test."""
    xyz = {s["site"]: np.asarray(s["socket_pose"][:3])-[0.,0.,RADIAL_APPLE_M] for s in sites}
    near = [s for s in sites if math.dist(xyz[s["site"]], bases[0][:3]) <= .95]
    views = []
    for base in bases:
        inverse = Rotation.from_quat(base[3:]).inv()
        pose = measured_xyz_yaw(base)
        candidates = []
        for item in near:
            name = item["site"]
            p = inverse.apply(xyz[name]-base[:3])
            uv = projection(item, pose, base[2])
            if (uv is not None and p[2] > .22 and
                    NEAR_SHOULDER_M <= math.dist(p, LITE6_SHOULDER) <= FAR_SHOULDER_M):
                candidates.append(dict(site=name, tree=item["tree"], uv=uv))
        candidates.sort(key=lambda c: c["uv"][0])
        if (len(candidates) != 2 or target not in (c["site"] for c in candidates) or
                candidates[1]["uv"][0]-candidates[0]["uv"][0] < 2*PAIR_MIN_PIXELS or
                math.dist(*(xyz[c["site"]] for c in candidates)) < PAIR_MIN_METRES):
            return None
        views.append(candidates)
    names = [c["site"] for c in views[0]]
    if any([c["site"] for c in v] != names for v in views):
        return None
    i = names.index(target)
    return dict(context_site=names[1-i], context_tree=views[0][1-i]["tree"], side=("left","right")[i], views=views)


def change(argv, name, count, values):
    at = argv.index("--"+name)+1
    argv[at:at+count] = [str(v) for v in values]


def register(args):
    cat, roster, screen, map_cfg, centering, stem_protocol = (
        read(x) for x in (args.catalog,args.roster,args.screen,args.map_protocol,args.centering,args.stem_protocol))
    require_hashes(cat["fingerprints"] | roster["inputs"] | centering["inputs"] | stem_protocol["inputs"])
    for path in (args.catalog,args.screen,args.map_protocol):
        if roster["inputs"].get(str(path)) != file_hash(path):
            raise ValueError("The geometry, map, and prior model lineage must agree")
    old_path, fit_path = (Path(centering[k]) for k in ("plan","fit"))
    old, fit = read(old_path), read(fit_path)
    require_hashes(old["inputs"] | fit["plan"])
    analysis = read(Path(old["analysis"]))
    require_hashes(analysis["inputs"])
    if (screen["schema"] != SCREEN_SCHEMA or
            old["analysis"] not in fit["plan"] or
            analysis["inputs"].get(str(args.stem_protocol)) != file_hash(args.stem_protocol)):
        raise ValueError("The mobile stem weights do not match the declared split")
    excluded = set(roster["prior_adapter_trees"]) | set(stem_protocol["groups"]["train"]) | set(stem_protocol["groups"]["calibration"])
    grid = Grid.read(Path(map_cfg["full_map"]))
    native = Path(cat["source"])/"rdk"
    parent = grid.verify_parent(Grid.read(native/"map.yaml"))
    planner = yaml.safe_load((native/"nav2.yaml").read_text())["planner_server"]["ros__parameters"]["GridBased"]
    if planner["motion_model_for_search"] != "DUBIN":
        raise ValueError("The reference planner must use a forward-only motion model")
    radius = planner["minimum_turning_radius"]
    wood_path = Path(cat["wood_cache"])
    wood = read(wood_path)
    pixels, overlay = grid.collision_projection(wood["vertices_in_world"],wood["triangles"],WOOD_BAND)
    grid = replace(grid,pixels=pixels)
    hull = footprint_rectangle(map_cfg["footprint"],map_cfg["padding_m"])
    baseline_hull = footprint_rectangle(map_cfg["footprint"],map_cfg["padding_m"],LEG_M,LEG_M)
    rows = []
    for item in screen["records"]:
        if item["site"] != args.site or "passed" not in item["plan"]:
            continue
        if item["tree"] in excluded:
            raise ValueError("Registered test target overlaps fitted/calibration trees")
        park = item["park"]
        info = dict(site=item["site"],tree=item["tree"],pose_index=item["index"],park=park,
                    straight_baseline_clear=grid.covers_footprint(park,baseline_hull),
                    arm_all_terrain=bool(item["plan"]["passed"] and item["passes"]==2))
        rows.append(info)
        if not info["arm_all_terrain"]:
            continue
        bases = [item["base"],*(h["pose"] for h in item["robust"] if "pose" in h)]
        pair = geometric_pair(item["site"],cat["sites"],bases)
        info["geometric_pair"] = pair
        if pair is not None and pair["context_tree"] not in excluded:
            info["ingress"] = leg(grid,hull,park,radius,-1)
            info["egress"] = leg(grid,hull,park,radius,1)
    ready = [r for r in rows if all(r.get(k,{}).get("selected") for k in ("ingress","egress"))]
    chosen = min(ready,key=lambda r:(sum(abs(r[k]["selected"]["curvature_m_inv"]) for k in ("ingress","egress")),
                                     r["pose_index"]),default=None)
    inputs = fingerprints((Path(__file__),args.roster,args.screen,args.catalog,args.map_protocol,
                           args.centering,args.stem_protocol,grid.path,grid.image_path,wood_path,
                           native/"nav2.yaml",old_path,fit_path))
    args.output.mkdir(parents=True,exist_ok=False)
    evidence = args.output/"screening.json"
    save(evidence,dict(schema=SCHEMA,inputs=inputs,selected_pose=chosen["pose_index"] if chosen else None,
         excluded_fitted_trees=sorted(excluded),radius_m=radius,footprint_with_padding=hull,
         padding_m=map_cfg["padding_m"],map_crop=parent,wood_projection=overlay,rows=rows,
         scope="Geometric screening only; the camera, native planner, motion and contact are not pre-certified."))
    if chosen is None:
        raise RuntimeError(f"No paired forward station passed; see {evidence}")
    pair = chosen["geometric_pair"]
    route = pair["side"]
    original = old["routes"]["left"]
    argv = list(original["argv"])
    for key,value in (("site",args.site),("context-site",pair["context_site"]),("instruction-side",route)):
        change(argv,key,1,[value])
    for key,pose in (("start",chosen["ingress"]["selected"]["path"][0]), ("park",chosen["park"]),
                     ("exit",chosen["egress"]["selected"]["path"][-1])):
        change(argv,key,3,pose)
    argv.remove("--cargo-pose-curve")  # The former straight cargo controller cannot follow the new curved leg.
    plan = args.output/"mobile_plan.json"
    save(plan,old | dict(inputs=old["inputs"]|fingerprints([evidence,Path(__file__)]),
         routes={route:dict(argv=argv,site=args.site,delta_m=original["delta_m"],tree=chosen["tree"])},
         scope="New target and measured-geometry-informed pose. Native Nav2 plans both legs independently."))
    save(args.output/"centering_protocol.json",centering | dict(plan=str(plan),
         inputs=centering["inputs"]|fingerprints([evidence,plan,Path(__file__)]),
         scope="Frozen V23 vision and stem parameters; new paired target with forward Dubins route endpoints."))
    print(json.dumps(dict(site=args.site,context=pair["context_site"],side=route,pose=chosen["pose_index"],
                          straight_baseline_clear=chosen["straight_baseline_clear"],
                          curvature=[chosen[k]["selected"]["curvature_m_inv"] for k in ("ingress","egress")])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog","roster","screen","map-protocol","centering","stem-protocol","output"):
        p.add_argument("--"+name,required=True,type=lambda value: Path(value).resolve())
    p.add_argument("--site",required=True)
    register(p.parse_args())


if __name__ == "__main__":
    main()
