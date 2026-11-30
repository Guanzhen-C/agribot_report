"""Collect crossed physical twig and wrist views with the gripper restrained open."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .collect import simulation_slot
from .joint_stations import digest, read, save
from .orchard_anchor_route_bank import T_SIM_NS, T_WALL_NS, isolated, measured
from .orchard_fixture_feasibility import FIXTURE_ID, SCHEMA as SEARCH, SIDES, collision_fixture, frame_pose
from .stem_match_plan import comparable, pose_gap
from .terminal_view_capture import compose


SCHEMA = "position-qualified-physical-twig-routes-v74"
PROFILES = ("natural",*SIDES)
STASH = (0.,0.,8.,0.,0.,0.,1.)
SEED = 2026112174


def freeze(qualified, prior, optics, root):
    case = read(qualified)
    bank = read(prior/"protocol.json")
    if case["schema"]!=SEARCH:
        raise ValueError("First register and check both matched fixture profiles")
    fit = read(optics)
    signed = case["inputs"]|bank["inputs"]|fit["plan"]|fingerprints(
        [qualified, prior/"protocol.json",optics,Path(__file__)])
    require_hashes(signed)
    excluded = set(bank["excluded"])
    jobs = []
    for row in case["rows"]:
        job = row["job"]
        if job["tree"] in excluded:
            raise ValueError("No held-out confirmation trees in development capture")
        info = dict(job=job,qualification=row["state"],profiles=row["profiles"],design=row["receipt"])
        if row["state"]=="qualified":
            pattern = [tuple(row["profiles"][s][k] for k in ("radius_m","length_m")) for s in SIDES]
            if pattern[0]!=pattern[1]:
                raise ValueError("Branch conditions do not have an identical surveyed shape")
            paths = prior/job["id"]
            info.update(source=str(paths),order=sorted(PROFILES,key=lambda p:digest(SEED,job["tree"],p)),
                        role_order=sorted(SIDES,key=lambda p:digest(SEED,"role",job["tree"],p)))
        jobs.append(info)
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",dict(schema=SCHEMA,inputs=signed,jobs=jobs,chain=bank["chain"],
         catalogue=bank["catalogue"],optics=str(optics),scope="Actual moving-arm RGB-D in private Gazebo. "
         "The vehicle is fixed, the fruit is never moved, and no jaw or detachment command is issued."))


def twig_world(file, placement):
    if file.is_symlink():
        raise ValueError("Patches are allowed only on the generated private world")
    doc = ET.parse(file)
    root = doc.find("world")
    piece = ET.SubElement(root,"model",name=FIXTURE_ID)
    ET.SubElement(piece,"static").text = "true"
    ET.SubElement(piece,"pose").text = "0 0 8 0 0 0"
    link = ET.SubElement(piece,"link",name="twig")
    for tag in ("visual","collision"):
        obj = ET.SubElement(link,tag,name="wood")
        cyl = ET.SubElement(ET.SubElement(obj,"geometry"),"cylinder")
        ET.SubElement(cyl,"radius").text = str(placement["radius_m"])
        ET.SubElement(cyl,"length").text = str(placement["length_m"])
        if tag=="visual":
            colour = ET.SubElement(obj,"material")
            ET.SubElement(colour,"ambient").text = ".24 .16 .08 1"
            ET.SubElement(colour,"diffuse").text = ".31 .22 .12 1"
    doc.write(file,encoding="utf-8")


def in_base(world, base):
    inv = Rotation.from_quat(base[3:]).inv()
    xyz = inv.apply(np.subtract(world[:3],base[:3]))
    quat = inv*Rotation.from_quat(world[3:])
    return [*xyz.tolist(),*quat.as_quat().tolist()]


def install(arm, placement, base):
    from moveit_msgs.msg import CollisionObject, PlanningScene, PlanningSceneComponents, PlanningSceneWorld
    from moveit_msgs.srv import GetPlanningScene
    from .chain_oracle import pose_parts
    from .orchard_same_pose_branch_probe import position_fixture

    remove = CollisionObject(id=FIXTURE_ID,operation=CollisionObject.REMOVE)
    arm.apply_scene(PlanningScene(world=PlanningSceneWorld(
                     collision_objects=[remove if placement is None else collision_fixture(placement,base)])))
    req = GetPlanningScene.Request(components=PlanningSceneComponents(
                                   components=PlanningSceneComponents.WORLD_OBJECT_GEOMETRY))
    active = [p for p in arm.call("/get_planning_scene",GetPlanningScene,req).scene.world.collision_objects
              if p.id==FIXTURE_ID]
    if placement is None:
        if active:
            raise RuntimeError("The previous fixture is still in the planning scene")
        position_fixture(arm,FIXTURE_ID,STASH)
        return None
    if (len(active)!=1 or len(active[0].primitives)!=1 or
            not np.allclose(active[0].primitives[0].dimensions,[placement["length_m"],placement["radius_m"]],
                            atol=1e-9,rtol=0)):
        raise RuntimeError("Planning fixture does not match the physical cylinder dimensions")
    p,q = pose_parts(active[0].primitive_poses[0])
    if max(pose_gap([*p,*q.as_quat()],in_base(placement["pose"],base)))>1e-7:
        raise RuntimeError("The two collision representations have different fixture poses")
    checked_start(arm)
    return position_fixture(arm,FIXTURE_ID,placement["pose"])


def checked_start(arm):
    from moveit_msgs.srv import GetStateValidity
    from .contact_protocol import OPEN_M
    from .contact_trial import VALIDATION_GROUP

    q = arm.state()
    if (not arm.parking_engaged or arm.transit_status is not True or
            max(abs(s-OPEN_M) for s in q.joint_state.position[-2:])>.0004):
        raise RuntimeError("Require the measured restrained open arm at the registered park")
    rule = GetStateValidity.Request(robot_state=q,group_name=VALIDATION_GROUP)
    result = arm.call("/check_state_validity",GetStateValidity,rule)
    if not result.valid:
        raise RuntimeError(f"Live state hits a collider: {[(c.contact_body_1,c.contact_body_2) for c in result.contacts]}")
    return q


def send(arm, planned, track):
    from .orchard_deadline_harvest import matching_state

    live = checked_start(arm)
    if not matching_state(planned,live):
        raise RuntimeError("A checked arm path no longer starts at the current joints")
    arm.execute(track)


def route(arm, pick, tree, goals, at, directory, initial_stamp):
    from agribot_hil_apple.harvest import pose
    from .approach_trial import snapshot
    from .chain_oracle import finish_state
    from .orchard_anchor_measured_handoff import reserve_s
    from .orchard_deadline_harvest import plan_duration
    from .orchard_oblique_views import trajectory_record

    def path(start, end):
        return arm.cartesian(start,pose(end[:3],end[3:]))

    clock = lambda:arm.get_clock().now().nanoseconds
    begin,wall = clock(),time.monotonic_ns()
    item = dict(status="pending",begin_ns=begin,wall_start_ns=wall,goals=goals,frames={},legs=[])
    try:
        assumed = checked_start(arm)
        forecast = []
        for goal in goals:
            leg = path(assumed,goal)
            forecast.append(plan_duration(leg))
            assumed = finish_state(leg,assumed)
    except (RuntimeError,TimeoutError,ValueError) as exc:
        return item|dict(status="planner_rejected",error=str(exc),returned=True,reached_legs=0)
    item["reserved_s"] = reserve_s(forecast[:3],3)
    applied = False
    stages = ("first","second","terminal")
    stamps = initial_stamp
    try:
        for i,(stage,goal) in enumerate(zip(stages,goals[:3],strict=True)):
            real = checked_start(arm)
            leg = path(real,goal)
            reserve = reserve_s([plan_duration(leg),*forecast[i+1:3]],3-i)
            if clock()-begin+math.ceil(reserve*1e9)>T_SIM_NS or time.monotonic_ns()-wall>=T_WALL_NS:
                item["status"] = "budget_rejected"
                break
            applied = True
            send(arm,real,leg)
            at(goal)
            frame = snapshot(pick,directory/(stage+".npz"),goal[:3],stamps)
            at(goal)
            stamps = frame["matched_ns"]
            item["frames"][stage] = frame
            item["legs"].append(trajectory_record(leg))
        if len(item["frames"])==3:
            end = max(stamps)
            elapsed = (time.monotonic_ns()-wall)*1e-9
            item.update(frame_end_ns=end,elapsed_s=(end-begin)*1e-9,elapsed_wall_s=elapsed,
                        truth_at_terminal=tree.measure(),
                        status="measured" if end-begin<=T_SIM_NS and elapsed*1e9<=T_WALL_NS
                        else "motion_budget_exceeded")
    except (RuntimeError,TimeoutError,ValueError) as exc:
        item.update(status="interrupted",error=str(exc))
    try:
        if applied:
            actual = checked_start(arm)
            leg = path(actual,goals[-1])
            send(arm,actual,leg)
            item["legs"].append(trajectory_record(leg))
        result = at(goals[-1])
        item.update(returned=True,restored_pose=result,reached_legs=len(item["frames"])+1)
    except (RuntimeError,TimeoutError,ValueError) as exc:
        item.update(returned=False,return_error=str(exc),reached_legs=len(item["frames"]))
    return item


def observe(arm, data, manifest, out):
    from task_vla_rollout import WholePick
    from .approach_trial import snapshot
    from .contact_protocol import OPEN_M
    from .stem_match_trial import TreeFixture

    old = Path(data["source"])
    setup = read(old/"setup.json")
    original_base = setup["base"]
    _, _, q = frame_pose(old/"natural/initial.npz")
    casebook = {name:read(old/"natural"/name/"option.json") for name in SIDES}
    targets = [*setup["origin"]]
    true_base = arm.wait_observation()["base_in_world"]
    if not comparable(targets,true_base,targets,original_base):
        raise RuntimeError("The measured parked vehicle is outside the original matching tolerance")

    arm.parking_fixture(True)
    arm.transit_hold(True)
    body = arm.wait_observation()
    base = body["base_in_world"]
    if not comparable(targets,base,targets,original_base):
        raise RuntimeError("Engaging the parking fixture changed the registered base")
    model, = manifest["pickup_stops"][0]["target_models"]
    pick = WholePick(arm,[model],"left",out/"capture_only")
    tree = TreeFixture(arm,model)
    live_origin = in_base(compose(original_base,setup["origin"]),base)
    live_terminal = in_base(compose(original_base,setup["terminal"]),base)
    identity = setup|dict(base=base,origin=live_origin,terminal=live_terminal,stem_pose=tree.nominal,
                         model=model,physical_can=False)
    save(out/"setup.json",identity)

    def at(goal):
        now = arm.wait_observation()
        tcp = measured(arm)
        fruit = next(x for x in now["fruits"] if x["model"]==model)
        if (not comparable(tcp,now["base_in_world"],goal,base) or
                not arm.parking_engaged or arm.transit_status is not True or
                max(abs(v-1.)*OPEN_M for v in arm.opening())>.0004 or
                math.dist(fruit["socket_in_world"],tree.nominal[:3])>.001):
            raise RuntimeError("The parked arm, open restraint, or original fruit changed")
        return tcp

    try:
        arm.environment(body)
        stamp = (-1,-1)
        for profile in data["order"]:
            directory = out/profile
            directory.mkdir()
            assignment = data["profiles"].get(profile)
            restored = True
            item = dict(profile=profile,options={},fixture=assignment)
            try:
                item["physical_fixture"] = install(arm,assignment,base)
                current = checked_start(arm)
                if not comparable(measured(arm),base,live_origin,base):
                    goal = arm.ik(live_origin[:3],live_origin[3:],arm.state(q))
                    send(arm,current,arm.plan(current,goal))
                at(live_origin)
                item["initial"] = snapshot(pick,directory/"initial.npz",live_origin[:3],stamp)
                stamp = item["initial"]["matched_ns"]
                item["status"] = "initial_measured"
                for role in data["role_order"]:
                    opt = directory/role
                    opt.mkdir()
                    observed = [frame_pose(Path(casebook[role]["frames"][k]["path"]))[0]
                                for k in ("first","second")]
                    goals = [in_base(compose(body_frame,tcp),base) for tcp,body_frame in observed]+[
                            live_terminal,live_origin]
                    receipt = route(arm,pick,tree,goals,at,opt,stamp)
                    path = opt/"option.json"
                    save(path,receipt)
                    item["options"][role] = str(path)
                    print(json.dumps(dict(tree=setup["tree"],profile=profile,role=role,
                                          status=receipt["status"],error=receipt.get("error"))),flush=True)
                    restored = receipt["returned"]
                    if not restored:
                        break
            except (RuntimeError,ValueError,TimeoutError) as exc:
                item.update(status="profile_veto",error=str(exc))
            finally:
                save(directory/"case.json",item)
            if not restored:
                raise RuntimeError("Could not restore the checked pregrasp between alternatives")
            install(arm,None,base)
        save(out/"completed.json",dict(tree=setup["tree"],site=setup["site"],closure_commands=0,physical_can=False))
    finally:
        arm.destroy_subscription(pick.overview_sub)
        if pick.overview_depth_sub is not None:
            arm.destroy_subscription(pick.overview_depth_sub)
        arm.parking_fixture(False)


def worker(root, number, out):
    import rclpy
    from full_local import prepare, start_stack
    from .contact_trial import ContactHarvester, add_validation_group
    from .stem_view_trial import light_private_world

    isolated()
    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    data, = [d for d in cfg["jobs"] if d["job"]["tree"]==number and d["qualification"]=="qualified"]
    job = data["job"]
    cat = read(Path(cfg["catalogue"]))
    out.mkdir()
    scene = out/"scene"
    manifest = prepare(Path(cat["source"]),scene,True,job["park"],True,wood_cache=Path(cat["wood_cache"]),
                       paper_sites=[job["site"]],paper_chain=dict(weights=cfg["chain"],overview_first=True,
                                                                 order="learned",budget=14,ik_sec=.32,plan_sec=.75))
    model, = manifest["pickup_stops"][0]["target_models"]
    light_private_world(scene/"world.sdf",model,job)
    twig_world(scene/"world.sdf",data["profiles"][SIDES[0]])
    add_validation_group(scene/"rdk/arm_moveit.yaml")
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    rclpy.init()
    try:
        with ExitStack() as stack:
            start_stack(stack,scene,out,True)
            arm = ContactHarvester(scene/"rdk",out)
            try:
                observe(arm,data,manifest,out)
            finally:
                arm.destroy_node()
    finally:
        rclpy.try_shutdown()


def record(root, limit):
    isolated()
    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    with simulation_slot():
        items = [j for j in cfg["jobs"] if j["qualification"]=="qualified" and
                 not (root/(j["job"]["id"]+".json")).exists()]
        for data in items[:limit]:
            job = data["job"]
            out = root/job["id"]
            cmd = [sys.executable,"-m",__spec__.name,"worker","--root",str(root),"--tree",str(job["tree"]),
                   "--output",str(out)]
            with out.with_suffix(".log").open("x") as log:
                proc = subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=False,
                                      env=dict(os.environ,ROS_LOG_DIR=str(root/"ros")))
            files = [p for p in out.rglob("*") if p.is_file() and p.suffix in (".npz",".json",".jsonl",".sdf")]
            save(out.with_suffix(".json"),dict(job=job,process_exit=proc.returncode,inputs=fingerprints(files)))
            print(json.dumps(dict(tree=job["tree"],exit=proc.returncode)),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","record","worker"))
    for name in ("root","qualified","prior","optics","output"):
        parser.add_argument("--"+name,required=name=="root",type=lambda p:Path(p).resolve())
    parser.add_argument("--tree",type=int)
    parser.add_argument("--limit",type=int,default=100)
    args = parser.parse_args()
    if args.command=="freeze":
        freeze(args.qualified,args.prior,args.optics,args.root)
    elif args.command=="record":
        record(args.root,args.limit)
    else:
        worker(args.root,args.tree,args.output)
