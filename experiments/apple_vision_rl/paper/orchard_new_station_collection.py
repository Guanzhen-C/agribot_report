"""Collect previously unharvested orchard fruit at independently planned route stations."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
import fcntl
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from ..parked_scene import MountedArm
from . import continuous_loaded_carry as loaded, orchard_arm_clock_replay as arm_clock
from . import orchard_orbit_carry_probe as orbit, orchard_physical_pick as physical
from . import orchard_stem_twist_teacher as stem, orchard_stowed_adaptive as adaptive
from . import orchard_stowed_collection as batch
from .approach_capture import fingerprints, require_hashes
from .full_orchard_arm_preflight import SCHEMA as NATIVE_ARM
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid


DOMAIN = "98"
SCHEMA = "original-23-point-native-frontier-station-v1"
RESERVED = {22,47,114,195,214,237,311,318}


def assert_scope():
    cyclonedds = os.environ.get("CYCLONEDDS_URI","")
    if ((os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=(DOMAIN,"1") or
        os.environ.get("ROS_DISCOVERY_SERVER") or f'id="{DOMAIN}"' not in cyclonedds):
        raise RuntimeError("Use only the dedicated loopback stationary simulator slot")


def native_station(document, site, record):
    if document.get("schema") != NATIVE_ARM:
        return False
    angle = record.get("angle")
    return bool(record.get("state")=="complete_chain_found" and isinstance(angle,list) and len(angle)==2 and
        any(r.get("angle")==angle and r.get("labels")==[1,1,1,1] for r in record.get("checked",[])) and
        any(r["site"]==site and record in r.get("passing",[]) for r in document["results"]))


def prepare(args):
    fixed, ledger, coverage = map(read,(args.fixed,args.ledger,args.coverage))
    inventory_path = Path(coverage["source"])
    inventory = read(inventory_path)
    if ([r["waypoint"] for r in coverage["full_waypoints"]]!=list(range(1,24)) or
        [r["pose"] for r in coverage["full_waypoints"]]!=fixed["waypoints"] or
        inventory["anchors"]!=coverage["full_waypoints"] or
        any(coverage["inputs"].get(k)!=v for k,v in fingerprints([args.fixed,inventory_path]).items())):
        raise ValueError("Station coverage must still reference the original ordered 23-point route")
    require_hashes(fixed["inputs"]|coverage["inputs"])
    registered = {r["site"]:r for r in coverage["rows"]}
    if registered.keys() != ledger["sites"].keys():
        raise ValueError("Do not change the original orchard fruit inventory")
    forest = read(args.wood)
    grid = Grid.read(Path(fixed["map"]))
    wood = replace(grid,pixels=grid.collision_projection(forest["vertices_in_world"],forest["triangles"],WOOD_BAND)[0])
    scene = Path(fixed["source"])
    nav = scene/"rdk/nav2.yaml"
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    bench = read(args.bench)
    if not bench["all_pass"] or not 0.<bench["grip_stiffness_n_m"]<2000.:
        raise ValueError("Require qualified physical stem contact and suspension data")
    physics, = [Path(p) for p in bench["inputs"] if Path(p).name=="libapple_research_stem_break.so"]
    require_hashes(bench["inputs"])
    prior = set(args.exclude)
    all_candidates = {}
    for report in sorted(args.reports.rglob("arm_preflight.json")):
        doc = read(report)
        if doc.get("schema") != NATIVE_ARM:
            continue
        options = []
        for summary in doc["results"]:
            site = summary["site"]
            if (site not in registered or not site.startswith("background_") or site in prior or
                ledger["sites"][site]["full_route"] or summary["tree"] in RESERVED | set(args.held_tree)):
                continue
            if summary["tree"] != registered[site]["tree"]:
                raise ValueError("Report reference differs from the original tree")
            for option in summary.get("passing",[]):
                if not native_station(doc,site,option):
                    continue
                park = option["park"]["pose"]
                arc = option["park"].get("arc_m",-1.)
                if not 0.<=arc<=coverage["full_waypoints"][-1]["arc_m"] or not (
                    grid.covers_footprint(park,footprint) and wood.covers_footprint(park,footprint)):
                    continue
                gap = float(option.get("measurement_gap_m",1.))
                if not 0.<=gap<=1.:
                    continue
                options.append((site,summary["tree"],option,park,arc,gap))
        if not options:
            continue
        try:
            require_hashes(doc["inputs"])
        except (ValueError,OSError):
            print(json.dumps(dict(skipped_changed_source=str(report))),flush=True)
            continue
        for site,tree,option,park,arc,gap in options:
            rank = (option.get("perturbations_passing",0),-gap)
            if site in all_candidates and rank<=all_candidates[site][0]:
                continue
            all_candidates[site] = (rank,dict(site=site,tree=tree,park=park,arc_m=arc,angles=option["angle"],
                source_station=option,report=str(report),fruit_xyz=registered[site]["socket_pose"][:3]))
    rows = batch.diverse([p for _,p in all_candidates.values()],args.count)
    if len(rows)<min(6,args.count):
        raise ValueError("Too few fresh original fruit passed both native and footprint admission")
    args.root.mkdir(parents=True,exist_ok=False)
    signed = fingerprints([Path(__file__),Path(adaptive.__file__),Path(loaded.__file__),Path(batch.__file__),
        args.fixed,args.ledger,args.coverage,inventory_path,args.bench,args.wood,nav,grid.path,grid.image_path,
        scene/"world.sdf",scene/"vehicle.sdf",scene/"vehicle.urdf",*(Path(p["report"]) for p in rows)]) | bench["inputs"]
    jobs = []
    for i,r in enumerate(rows,1):
        key = f"{i:03d}_{r['site']}"
        case = args.root/f"{key}_plan.json"
        save(case,r|dict(schema=SCHEMA,bench=str(args.bench),source=str(scene),wood=str(args.wood),physics=str(physics)))
        jobs.append(r|dict(key=key,reference=str(case)))
        signed |= fingerprints([case])
    save(args.root/"protocol.json",dict(schema=SCHEMA,tasks=jobs,inputs=signed,bench=str(args.bench),source=str(scene),
        scope="Only native planning witnesses so far. Independent actual stow, stem physics and stable tray required."))
    print(json.dumps(dict(native_candidates=len(all_candidates),scheduled=len(jobs),prior_full_route=sum(bool(x['full_route']) for x in ledger['sites'].values()))),flush=True)


def run_parked(reference, bench_path, out, mode):
    import full_local as engine
    import rclpy

    assert_scope()
    case, bench = read(reference),read(bench_path)
    proof = read(Path(case["report"]))
    if (case["schema"]!=SCHEMA or Path(case["bench"])!=bench_path or
        not native_station(proof,case["site"],case["source_station"]) or case["site"]=="background_340"):
        raise RuntimeError("Independent plant requires a signed and geometrically qualified original park")
    pins = proof["inputs"] | bench["inputs"] | fingerprints([reference,bench_path,Path(case["report"]),Path(__file__)])
    require_hashes(pins)
    source = Path(case["source"])
    out.mkdir(parents=True,exist_ok=False)
    scene, trace = out/"scene",out/"stem_trace.jsonl"
    world = engine.prepare(source,scene,True,park_pose=case["park"],whole_task=True,wood_cache=Path(case["wood"]),paper_sites=[case["site"]])
    physical.mount_physics(scene,Path(case["physics"]),trace,bench["grip_stiffness_n_m"])
    (out/"episodes"/case["site"]).mkdir(parents=True)
    model, = world["pickup_stops"][0]["target_models"]
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    plant = MountedArm(ET.parse(scene/"vehicle.urdf").getroot())
    pins |= fingerprints([scene/"world.sdf",scene/"rdk/mission.json",scene/"vehicle.urdf"])
    save(out/"physical_trial_plan.json",dict(site=case["site"],park=case["park"],angle=case["angles"],inputs=pins,
        grasp_depth_m=.020,scope="Unharvested original native-station candidate; actual plant independently verified below."))
    lockfile = Path("/tmp")/f"orchard-arm-only-{os.getuid()}-{DOMAIN}.lock"
    with lockfile.open("a") as lock, ExitStack() as stack:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        rclpy.init(args=[])
        stack.callback(rclpy.try_shutdown)
        guard = rclpy.create_node("orchard_native_station_guard",enable_rosout=False,start_parameter_services=False)
        try:
            deadline = time.monotonic()+.50
            while time.monotonic()<deadline:
                rclpy.spin_once(guard,timeout_sec=.04)
                if any(name!=guard.get_name() for name,_ in guard.get_node_names_and_namespaces()):
                    raise RuntimeError("The dedicated Gazebo domain is already occupied")
        finally:
            guard.destroy_node()
        physical.bringup(engine,stack,scene,out)
        stack.enter_context(engine.navigation_bridge()).permit(False)
        stack.enter_context(physical.observe_dense(out))
        arm = physical.teacher_class(engine,plant)(scene/"rdk",out,None,0.)
        stack.callback(arm.destroy_node)
        try:
            physical.wait_event(arm,trace,"anchored",model)
            arm.wait_observation()
            arm.wait_joint_goal(dict(zip(engine.JOINTS+engine.FINGERS,engine.STOW,strict=True)),.5)
            pose = arm.wait_observation()["base_in_world"]
            roll,pitch,yaw = Rotation.from_quat(pose[3:]).as_euler("xyz")
            if (math.dist(pose[:2],case["park"][:2])>.06 or abs(math.remainder(yaw-case["park"][2],math.tau))>.10 or
                max(abs(roll),abs(pitch))>.15):
                raise RuntimeError("Actual new station violates measured settling bounds")
            arm.parking_fixture(True)
            arm.transit_hold(False)
            result = physical.run_pick(arm,model,trace,case["angles"],.020,mode)
            arm.transit_hold(True)
            arm.parking_fixture(False)
        finally:
            arm.output.write_text(json.dumps(arm.report,indent=2)+"\n")
    require_hashes(pins)
    save(out/"physical_pick.json",dict(site=case["site"],model=model,base_in_world=pose,inputs=pins,
        evidence=fingerprints([trace,out/"harvest.json",out/"arm_commands.jsonl",out/"physical_trial_plan.json"]),
        scope="Actual independent manipulation after new station planning; no base-motion or learned-control claim",**result))


def worker(root,key):
    assert_scope()
    spec = read(root/"protocol.json")
    require_hashes(spec["inputs"])
    task, = [x for x in spec["tasks"] if x["key"]==key]
    reference, bench = Path(task["reference"]),Path(spec["bench"])
    out = root/"trials"/key
    first = orbit.carry

    def planned_case(a,b):
        if (a,b)!=(reference,bench):
            raise ValueError("Mismatched signed physical station")
        return {"site":task["site"]}

    def carry(*args):
        try:
            return first(*args)
        except RuntimeError as e:
            if str(e)!="No checked loaded trajectory around the shoulder reaches an inner tray slot":
                raise
        return loaded.carry(*args)

    with (patch.object(physical,"run",run_parked),patch.object(physical,"witnessed_reference",planned_case),
          patch.object(arm_clock,"check_scope",assert_scope),patch.object(orbit,"carry",carry),
          patch.object(stem,"TwistTraction",adaptive.Twist)):
        orbit.run(reference,bench,out)
    verified = batch.verify_pick(out,task)
    save(out/"verified_stow_to_tray.json",task|verified|dict(schema=batch.SCHEMA,complete_route=False,
        newly_qualified_original_station=True))
    print(json.dumps(dict(verified=key,site=task["site"],windows=verified["windows"])),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("prepare","run","worker"))
    path=lambda s:Path(s).resolve()
    for f in ("fixed","ledger","coverage","bench","wood","reports","root"):
        p.add_argument("--"+f,type=path,required=f=="root")
    p.add_argument("--exclude",action="append",default=[])
    p.add_argument("--held-tree",type=int,action="append",default=[])
    p.add_argument("--count",type=int,choices=range(6,31),default=16,metavar="6..30")
    p.add_argument("--key")
    a=p.parse_args()
    if a.command=="prepare":
        if not all((a.fixed,a.ledger,a.coverage,a.bench,a.wood,a.reports)):
            p.error("Registered orchard, route, bench and planning sources are required")
        prepare(a)
    elif a.command=="worker":
        worker(a.root,a.key)
    else:
        with patch.object(batch,"__spec__",__spec__):
            batch.campaign(a.root)
