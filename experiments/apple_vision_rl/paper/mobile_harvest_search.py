"""Joint road, no-contact wrist, and full harvest chain screening at distinct parks."""

import argparse
from collections import Counter
from dataclasses import replace
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .fruit_target import LITE6_SHOULDER, RADIAL_APPLE_M
from .heldout_orchard import screen_roads
from .heldout_results import unique
from .joint_stations import LEG_M, WOOD_BAND, digest, footprint_rectangle, read, save, snap
from .mechanical_view_graph import ACTIONS, calibrated_camera, view_tcp
from .mobile_map import Grid
from .terrain_replay import registered_mesh
from .wrist_view_geometry import MIN_PARALLAX_M


SCHEMA = "robust-mobile-harvest-stations-v1"
SEED = 2026112110
NEW_TREES = 8
PARK_BUDGET = 10
XY_GAP = .065
YAW_GAP = math.radians(10.)
PROBE_LIMIT = 180


def canopy_point(site, base):
    world = np.asarray(site["socket_pose"][:3])-[0.,0.,RADIAL_APPLE_M]
    return Rotation.from_quat(base[3:]).inv().apply(world-base[:3])


def physical_park(base):
    return [*base[:2],float(Rotation.from_quat(base[3:]).as_euler("xyz")[2])]


def searchable(site, own_seeds):
    yield from own_seeds
    yield from (c["park"] for c in site["candidates"])
    center = np.asarray(site["socket_pose"][:2])
    for h,along,side,turned in itertools.product(range(-30,31,5),(.21,.27,.33,.39,.45,.51,.57),
              (-.42,-.36,-.30,-.24,-.18,.18,.24,.30,.36,.42), (0,180)):
        angle = math.radians(h+turned)
        c,s = math.cos(angle),math.sin(angle)
        p = center-[c*along-s*side,s*along+c*side]
        yield [*p.tolist(),math.remainder(angle,math.tau)]


def near_park(a,b):
    return math.dist(a[:2],b[:2]) < XY_GAP and abs(math.remainder(a[2]-b[2],math.tau)) < YAW_GAP


def view_envelope(base, site):
    from orchard_data import PAPER_OVERVIEW_POSE
    from task_vla_wire import OVERVIEW_FOV

    point = canopy_point(site,base)
    camera = Rotation.from_euler("xyz",PAPER_OVERVIEW_POSE[3:]).inv()
    fwd,left,up = camera.apply(point-PAPER_OVERVIEW_POSE[:3])
    if fwd<=.13:
        return False
    f = 320./math.tan(OVERVIEW_FOV/2.)
    u,v = 320.-f*left/fwd,240.-f*up/fwd
    if not (24<=u<616 and 24<=v<456):
        return False
    views = {}
    for a in ACTIONS:
        try:
            tcp,q = view_tcp(point,a)
        except ValueError:
            continue
        views[a] = calibrated_camera(tcp,q)
    return any(math.dist(a[:3],b[:3])>=MIN_PARALLAX_M for a,b in itertools.combinations(views.values(),2))


def layout(site,originals,grid,footprint,padding,radius,model):
    hull = footprint_rectangle(footprint,padding)
    both = footprint_rectangle(footprint,padding,LEG_M,LEG_M)
    center = np.asarray(site["socket_pose"][:3])
    shortlist, seen = [],set()
    for pose in searchable(site,originals):
        p = snap(pose,grid)
        if tuple(p) in seen:
            continue
        seen.add(tuple(p))
        rot = Rotation.from_euler("z",p[2])
        target = rot.inv().apply(center-[*p[:2],.055])
        d = math.dist(target+[0.,0.,.02],LITE6_SHOULDER)
        if not .21<d<.59 or not grid.covers_footprint(p,hull):
            continue
        # Prefer a central reachable grasp and avoid installing a curved leg merely to get a smaller offset.
        straight = grid.covers_footprint(p,both)
        rank = abs(d-.355)+.05*abs(target[1])+.08*float(not straight)
        shortlist.append((rank,p,straight))
    ranked = sorted(shortlist,key=lambda r:(r[0],r[1]))
    proposals,counts = [],Counter(grid_parks=len(ranked))
    for rank,p,straight in ranked:
        if counts["prechecks"]>=PROBE_LIMIT:
            break
        if any(near_park(p,r["park"]) for r in proposals):
            continue
        counts["prechecks"] += 1
        try:
            bases = model(p)
        except ValueError:
            counts["terrain_rejected"]+=1
            continue
        if not all(grid.covers_footprint(physical_park(b),hull) for b in bases):
            counts["footprint_under_residual_rejected"]+=1
            continue
        if not all(view_envelope(b,site) for b in bases):
            counts["mounted_view_envelope_rejected"]+=1
            continue
        road = screen_roads(grid,footprint,padding,p,radius)
        if road is None:
            counts["road_rejected"]+=1
            continue
        proposals.append(dict(site=site["site"],park=p,bases=bases,rank=rank,straight=straight,**road))
        if len(proposals)==PARK_BUDGET:
            break
    return proposals,counts


def enroll(data,old_trial):
    diagnostic = {j["tree"] for j in old_trial["trials"]}
    cases = {c["tree"]:c for c in data["cases"] if c["audit_group"]=="strict"}
    new = sorted(set(cases)-diagnostic,key=lambda t:digest(SEED,"previously-unexecuted",t))[:NEW_TREES]
    if len(new)!=NEW_TREES or not diagnostic<=set(cases):
        raise ValueError("The fixed comparison must preserve all requested identities")
    return [(t,"first_mobile_screen" if t in new else "diagnostic",cases[t]) for t in (*new,*sorted(diagnostic))]


def freeze(data, roster_file, terrain_file, map_file, native, output):
    from .park_reach_search import model_pose, park_residual, wheel_offset

    optical = data/"protocol.json"
    cfg,roster,terrain,map_protocol,prior = [read(p) for p in
        (optical,roster_file,terrain_file,map_file,native/"trial.json")]
    require_hashes(cfg["inputs"]|roster["inputs"]|terrain["inputs"]|prior["inputs"])
    cat_path = Path(cfg["catalogue"])
    cat = read(cat_path)
    if (cfg["inputs"].get(str(roster_file))!=file_hash(roster_file) or
            any(h!=file_hash(cat_path) for h in (map_protocol["catalog_sha256"],terrain["catalogue_sha256"]))):
        raise ValueError("Do not mix parking or crop data from another orchard")
    source = Path(cat["source"])
    raster = Grid.read(Path(map_protocol["full_map"]))
    require_hashes(cat["fingerprints"]|{str(raster.path):map_protocol["map_yaml_sha256"],
                                     str(raster.image_path):map_protocol["map_image_sha256"]})
    raster.verify_parent(Grid.read(source/"rdk/map.yaml"))
    nav_path = source/"rdk/nav2.yaml"
    nav = yaml.safe_load(nav_path.read_text())["planner_server"]["ros__parameters"]["GridBased"]
    if nav["motion_model_for_search"]!="DUBIN":
        raise ValueError("This station search assumes the original forward-only Smac model")
    footprint,pad,radius = map_protocol["footprint"],map_protocol["padding_m"],nav["minimum_turning_radius"]
    meshfile = Path(cat["wood_cache"])
    mesh = read(meshfile)
    grid = replace(raster,pixels=raster.collision_projection(mesh["vertices_in_world"],mesh["triangles"],WOOD_BAND)[0])
    land,ground,wheels = registered_mesh(source/"world.sdf",source/"vehicle.sdf")
    wheel = wheel_offset(source/"vehicle.sdf")
    indexed = {r["tree"]:r for r in roster["trials"]}
    profiles = [dict(name="original_calibration",residual=terrain["calibration"])]
    measured = []
    for j in sorted(prior["trials"],key=lambda r:r["tree"]):
        path = native/"runs"/f"tree_{j['tree']:03d}_fixed"/"harvest.json"
        original = indexed[j["tree"]]["proposals"][j["archive"]["position_index"]]["park"]
        vehicle = unique(read(path)["events"],"native_checked_wrist_cue")["base"]
        profiles.append(dict(name=f"measured_tree_{j['tree']:03d}",
            residual=park_residual(ground,wheels,wheel,original,vehicle)))
        measured.append(path)
    profiles.append(dict(name="stop_short_stress",residual=[-.033,*terrain["calibration"][1:]]))
    trials = enroll(cfg,prior)
    files = fingerprints([Path(__file__),optical,roster_file,terrain_file,map_file,native/"trial.json",
                           raster.path,raster.image_path,land,nav_path,meshfile,cat_path,*measured])
    output.mkdir(parents=True,exist_ok=False)
    save(output/"roster.json",dict(schema=SCHEMA,inputs=files,profiles=profiles,catalogue=str(cat_path),
         seed=SEED,radius_m=radius,padding_m=pad,
         trials=[dict(tree=t,group=g,case=c) for t,g,c in trials],
         scope="Fixed identities before arm screening, four pose profiles; earlier pilot cases are diagnostic only."))
    sites = {s["site"]:s for s in cat["sites"]}
    records = []
    for tree,group,case in trials:
        site = sites[case["site"]]
        original = [r["park"] for r in indexed[tree]["proposals"] if r["site"]==site["site"]]
        positions = lambda p:[model_pose(ground,wheels,wheel,p,b["residual"]) for b in profiles]
        options,counts = layout(site,original,grid,footprint,pad,radius,positions)
        records.append(dict(tree=tree,site=site["site"],group=group,counts=counts,proposals=options))
        print(json.dumps(dict(tree=tree,counts=counts,selected=len(options))),flush=True)
    save(output/"geometry.json",dict(schema=SCHEMA,catalogue=str(cat_path),inputs=files|fingerprints([output/"roster.json"]),
             profiles=profiles,padding_m=pad,radius_m=radius,records=records))


def wrist_pair(oracle, expected):
    from .chain_oracle import NoPlan, finish_state

    views, rejected = {},[]
    for index in ACTIONS:
        try:
            tcp,q = view_tcp(expected,index)
            state = oracle.ik(tcp,q,oracle.start)
            back = oracle.trajectory(state,oracle.start)
        except (NoPlan,ValueError) as e:
            rejected.append([index,str(e)])
            continue
        views[index] = state,calibrated_camera(tcp,q),len(back.points)
    for a,b in itertools.permutations(views,2):
        x,cam,_ = views[a]
        y,other,return_samples = views[b]
        if math.dist(cam[:3],other[:3])<MIN_PARALLAX_M:
            continue
        try:
            start = finish_state(oracle.trajectory(oracle.start,x),oracle.start)
            follow = oracle.trajectory(start,y)
        except NoPlan as e:
            rejected.append([[a,b],str(e)])
            continue
        return dict(order=[a,b],parallax_m=math.dist(cam[:3],other[:3]),path_samples=[len(follow.points),return_samples])
    return dict(order=None,failures=rejected)


def arm_screen(root):
    from .anchored_reach import planning_session
    from .chain_oracle import STOW, state
    from .park_reach_search import SEARCH_ANGLES, Wood, certify, screen_one

    path = root/"geometry.json"
    record = read(path)
    require_hashes(record["inputs"])
    cat = read(Path(record["catalogue"]))
    wood = Wood(read(Path(cat["wood_cache"])))
    sites = {s["site"]:s for s in cat["sites"]}
    arms = root/"moveit"
    arms.mkdir()
    results = []
    angles = SEARCH_ANGLES
    with planning_session(arms,cat) as oracle:
        for t in record["records"]:
            name = t["site"]
            target = sites[name]
            rows = []
            for i,p in enumerate(t["proposals"]):
                nominal,*residuals = p["bases"]
                near = [item for item in cat["sites"] if max(abs(np.subtract(item["socket_pose"][:2],nominal[:2])))<=1.50
                        and item["socket_pose"][2]<=1.7]
                poses = [nominal,*residuals]
                receipt = dict(index=i,views=[],grasp=None,residual_chain=[],passed=False)
                for body in poses:
                    points,faces = wood.near(body)
                    oracle.start = state(STOW)
                    oracle.configure(body,points,faces,near,None)
                    if not oracle.start_valid:
                        receipt["views"].append(dict(stow_collision=oracle.start_contacts))
                        break
                if not receipt["views"]:
                    case = dict(joints=list(STOW),target=name,fruits=near)
                    receipt["grasp"] = chain = screen_one(oracle,nominal,wood,case,angles)
                    if "passed" in chain:
                        direction = chain["passed"]["world_direction"]
                        for body in residuals:
                            proof = certify(oracle,body,wood,case,direction)
                            receipt["residual_chain"].append(proof)
                            if proof["labels"]!=[1]*4:
                                break
                        else:
                            for body in poses:
                                points,faces = wood.near(body)
                                oracle.start = state(STOW)
                                oracle.configure(body,points,faces,near,None)
                                pair = wrist_pair(oracle,canopy_point(target,body))
                                receipt["views"].append(pair)
                                if pair["order"] is None:
                                    break
                            else:
                                receipt["passed"] = True
                rows.append(receipt)
                print(json.dumps(dict(tree=t["tree"],index=i,grasp=bool(receipt["grasp"] and "passed" in receipt["grasp"]),
                                      robust=receipt["passed"])),flush=True)
                if receipt["passed"]:
                    break
            result = dict(tree=t["tree"],group=t["group"],site=name,checks=rows,count=len(t["proposals"]),
                          selected=next((r["index"] for r in rows if r["passed"]),None))
            results.append(result)
            save(arms/f"{t['tree']:03d}.json",result)
    sources = fingerprints([path,Path(__file__),*sorted(arms.glob("[0-9][0-9][0-9].json"))])
    save(root/"screen.json",dict(schema=SCHEMA,inputs=sources,records=results,
        scope="First passing nominated pose per tree; complete planning chain across four body poses, no simulated movement."))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","screen"))
    for name in ("data","roster","terrain","map","native","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=name=="output")
    a = p.parse_args()
    if a.action=="freeze" and all((a.data,a.roster,a.terrain,a.map,a.native)):
        freeze(a.data,a.roster,a.terrain,a.map,a.native,a.output)
    elif a.action=="screen":
        arm_screen(a.output)
    else:
        p.error("Provide the fixed cohort, terrain, orchard map and earlier native baseline")


if __name__=="__main__":
    main()
