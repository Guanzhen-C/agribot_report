"""Screen original fruit at stopped poses with live optics and the stock arm planner."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from . import native_orchard_direction_budget as direction, native_orchard_identity_transfer as identity
from . import native_orchard_transfer as native, native_orchard_views as views
from .approach_capture import fingerprints, require_hashes
from .collect import simulation_slot
from .joint_stations import read, save
from .mobile_map import Grid


SCHEMA = "original-orchard-live-park-assay-v159-clock-witness"
MIN_STANCE_TOLERANCE_XY_M = .06
MAX_YAW_ERROR_RAD = .10
MAX_CHASSIS_TILT_RAD = .15
MAX_STANCE_DRIFT_M = .005
MAX_STANCE_DRIFT_RAD = .015


def shifted(park, offset):
    return [p+d for p,d in zip(park,offset,strict=True)]


def base_delta(registered, measured):
    yaw = Rotation.from_quat(measured[3:]).as_euler("xyz")[2]
    return [measured[0]-registered[0],measured[1]-registered[1],math.remainder(yaw-registered[2],math.tau)]


def shoulder_origin(urdf):
    doc = ET.parse(urdf)
    fixed, pivot = [doc.find(f"joint[@name='{name}']/origin") for name in
                    ("manipulator_mount_joint","manipulator_joint1")]
    reader = lambda x,key: list(map(float,x.get(key,"0 0 0").split()))
    return np.add(reader(fixed,"xyz"),Rotation.from_euler("xyz",reader(fixed,"rpy")).apply(reader(pivot,"xyz")))


def reach_proxy(park, delta, target, shoulder, z):
    def distance(pose):
        x,y,yaw = pose
        at = np.add((x,y,z),Rotation.from_euler("z",yaw).apply(shoulder))
        return math.dist(at,target)
    return max(distance(park),distance(shifted(park,delta)))


def freeze(survey, previous, out, new_stops):
    survey_file, lookup = survey/"verified_view_survey.json", survey/"protocol.json"
    screening, spec = read(survey_file), read(lookup)
    failed = previous/"failure.json"
    old_plan = previous/"protocol.json"
    trial = previous/"episode/trial"
    h = read(trial/"harvest.json")
    prior, status = read(old_plan), read(failed)
    if (screening["schema"] != views.SCHEMA or prior["schema"] != identity.SCHEMA or status["passed"] or
            str(survey_file) not in prior["inputs"] or not 1 <= new_stops <= 8):
        raise ValueError("Use the same original native survey and the measured earlier planning veto")
    inputs = screening["inputs"] | prior["inputs"] | status["inputs"] | fingerprints(
        [survey_file,lookup,old_plan,failed,trial/"harvest.json",trial/"nav_truth.jsonl",Path(__file__)])
    require_hashes(inputs)
    before = direction.stopped_base(trial,h["events"])
    control = prior["case"]
    target = control["target"]
    delta = base_delta(control["park"],before)
    source = Path(spec["source"])
    stock, world = native.source_manifest(source)
    if target not in views.fruit_poses(world):
        raise ValueError("Do not add, scale or change the original fruit in the park screen")
    anchor = stock["grasp_targets"][int(target.removeprefix(views.FRUIT))-1]
    shoulder = shoulder_origin(source/"vehicle.urdf")
    grid = Grid.read(source/"rdk/map.yaml")
    nav = yaml.safe_load((source/"rdk/nav2.yaml").read_text())
    footprint = yaml.safe_load(nav["local_costmap"]["local_costmap"]["ros__parameters"]["footprint"])
    cases = {}
    for rank,case in enumerate(screening["ranked"]):
        if case["target"] != target or case["id"] in cases:
            continue
        park = case["park"]
        arrived = shifted(park,delta)
        if not all(grid.covers_footprint(p,footprint) for p in (park,arrived)):
            continue
        cases[case["id"]] = dict(case=case, rank=rank, profile=[park,arrived],
            proxy_worst_m=reach_proxy(park,delta,anchor,shoulder,before[2]))
    if cases[control["id"]]["case"] != control:
        raise ValueError("The reference stop must remain in the same frozen cohort")
    selected = sorted([r for name,r in cases.items() if name != control["id"]],
                      key=lambda r:(r["proxy_worst_m"],r["rank"]))[:new_stops]
    selected.append(cases[control["id"]])
    out.mkdir(exist_ok=False,parents=True)
    plan = dict(schema=SCHEMA, source=str(source), survey=str(survey), reference=str(previous), inputs=inputs,
                nominal_then_witness=True, observed_offset=delta, target=target, rows=selected, possible=list(cases.values()),
                footprint=footprint, control=control["id"], scope="Fresh stationary Gazebo launches on the original "
                "terrain. No driving, arm motion, closure or cargo in this screen. The distance proxy only allocates queries.")
    save(out/"protocol.json",plan)
    return plan


def settled_pose(actual, requested, grid, footprint):
    roll,pitch,_ = Rotation.from_quat(actual[3:]).as_euler("xyz")
    dx,dy,theta = base_delta(requested,actual)
    if (math.hypot(dx,dy) > MIN_STANCE_TOLERANCE_XY_M or abs(theta) > MAX_YAW_ERROR_RAD or
            max(abs(roll),abs(pitch)) > MAX_CHASSIS_TILT_RAD or not grid.covers_footprint(shifted(requested,[dx,dy,theta]),footprint)):
        raise RuntimeError("The physical chassis did not settle inside the registered feasible parking stance")


def inspect_arm(arm, pick, target):
    from agribot_hil_apple.harvest import Harvester, pose
    from parked_scene import VIEW_DISTANCE
    from task_vla_rollout import quaternion, xyz

    options = Harvester.candidates(arm,models={target},maximum=1)
    if not options:
        raise RuntimeError("No original collision-checked approach")
    _, _, approach, pre = options[0]
    pick.q = quaternion(pre.orientation)
    pick.direction = Rotation.from_quat(pick.q).apply([0.,0.,1.])
    pick.target = xyz(pre.position)-(VIEW_DISTANCE-.035)*pick.direction
    plan = pick.plan_pregrasp(approach)
    end = plan.points[-1]
    measured = dict(zip(plan.joint_names,end.positions,strict=True))
    start = arm.state()
    delivered = arm.state([measured.get(name,value) for name,value in
                           zip(start.joint_state.name,start.joint_state.position,strict=True)])
    command = pose(pick.target+VIEW_DISTANCE*pick.direction,pick.q)
    advance = arm.cartesian(delivered,command)
    arm.event("native_stationary_pregrasp_chain_checked",model=target,pregrasp_points=len(plan.points),
              advance_points=len(advance.points),checked_from_end_of_planned_pregrasp=True)


def observed_fruits(observation):
    return {f["model"]:dict(socket=f["socket_in_world"],
            rpy=Rotation.from_quat(f["orientation_in_world"]).as_euler("xyz")) for f in observation["fruits"]}


def image_matches_station(witness, earlier, later):
    before,stamp,after = (witness[k] for k in ("before_sim_ns","frame_sim_ns","after_sim_ns"))
    tilt = Rotation.from_quat(earlier[3:]).inv()*Rotation.from_quat(later[3:])
    return (0 < before < stamp <= after and math.dist(earlier[:3],later[:3]) <= MAX_STANCE_DRIFT_M and
            tilt.magnitude() <= MAX_STANCE_DRIFT_RAD)


def sample(out, source, grid, footprint, row, index):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import Image
    import full_local as engine
    from simulate import save_image
    from task_vla_rollout import WholePick, visual_choices
    from task_vla_wire import OVERVIEW_FOV, OVERVIEW_POSE

    case, parked = row["case"], row["profile"][index]
    scene = out/"scene"
    out.mkdir(exist_ok=False,parents=True)
    result = dict(status="bootstrap",case=case,profile=index,requested=parked)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    try:
        engine.prepare(source,scene,True,park_pose=parked,whole_task=True,paper_chain={"overview_first":True})
        native.check_clone(source,scene)
        with patch.dict(os.environ,{"AGRIBOT_HIL_SCENE_ROOT":str(scene)}), ExitStack() as stack:
            engine.start_stack(stack,scene,out,True)
            arm = engine.TaskHarvester(scene/"rdk",out,None,0.,case["side"])
            stack.callback(arm.destroy_node)
            result["status"] = "settling"
            initial = arm.wait_observation()
            settled_pose(initial["base_in_world"],parked,grid,footprint)
            arm.parking_fixture(True)
            try:
                arm.transit_hold(False)
                requested = frozenset((case["target"],case["context"]))
                pick = WholePick(arm,requested,case["side"],out)
                sub = arm.create_subscription(Image,"/apple_rl/overview/depth/image_raw",
                                               pick.receive_overview_depth,qos_profile_sensor_data)
                result["status"] = "camera"
                try:
                    prior = arm.wait_observation()
                    before_ns = arm.get_clock().now().nanoseconds
                    rgb,depth,stamp = pick.overview_rgbd()
                    observation = arm.wait_observation()
                    after_ns = arm.get_clock().now().nanoseconds
                finally:
                    arm.destroy_subscription(sub)
                    arm.destroy_subscription(pick.overview_sub)
                base = observation["base_in_world"]
                settled_pose(base,parked,grid,footprint)
                witness = dict(before_sim_ns=before_ns,frame_sim_ns=stamp,after_sim_ns=after_ns,
                               before_base=prior["base_in_world"],after_base=base,
                               observer_wall_sec=[prior["stamp"],observation["stamp"]])
                save(out/"time_witness.json",witness)
                if not image_matches_station(witness,prior["base_in_world"],base):
                    raise RuntimeError("The image does not belong to a fresh stationary observation")
                joints = [arm.joints[name] for name in engine.JOINTS+engine.FINGERS]
                if any(abs(a-b)>.02 for a,b in zip(joints,engine.STOW,strict=True)):
                    raise RuntimeError("Require the original stowed start before any query")
                frame = dict(rgb=rgb,depth_m=depth,camera_in_world=base)
                support = views.image_support(frame,observed_fruits(observation),OVERVIEW_POSE,OVERVIEW_FOV)
                choices = visual_choices(observation,requested,rgb,OVERVIEW_POSE)
                np.savez_compressed(out/"mounted.npz",**frame,stamp_ns=stamp,
                                    joints=joints,fruit_observation=observation["stamp"])
                save_image(out/"mounted.png",rgb)
                save(out/"fruit_observation.json",observation)
                result.update(measured_base=base, choices=choices, support=support)
                result["status"] = "visual_veto"
                identity.confirm_selection(case,choices,"SELECT_"+case["side"].upper())
                if views.paired_order(support,case["target"],case["context"]) != case["side"]:
                    raise RuntimeError("The two original fruit regions did not have matching image depth")
                result["status"] = "approach_veto"
                inspect_arm(arm,pick,case["target"])
                if math.dist(base[:3],arm.wait_observation()["base_in_world"][:3]) > MAX_STANCE_DRIFT_M:
                    raise RuntimeError("Parking moved between optical and geometric qualification")
                result["status"] = "qualified"
            finally:
                arm.parking_fixture(False)
    except (RuntimeError,TimeoutError,ValueError) as error:
        result["reason"] = str(error)
        if result["status"] == "qualified":
            result["status"] = "shutdown_veto"
    finally:
        rclpy.try_shutdown()
    out_files = [scene/"world.sdf",out/"harvest.json",out/"mounted.npz",out/"mounted.png",
                 out/"fruit_observation.json",out/"time_witness.json"]
    result["inputs"] = fingerprints([p for p in out_files if p.is_file()])
    save(out/"result.json",result)
    print(json.dumps(dict(park=case["id"],profile=index,status=result["status"],reason=result.get("reason"))),flush=True)
    return result


def assay(survey, previous, out, new_stops):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY")) != ("95","1"):
        raise RuntimeError("This parked screen accepts only private loopback ROS domain 95")
    plan = freeze(survey,previous,out,new_stops)
    source = Path(plan["source"])
    grid = Grid.read(source/"rdk/map.yaml")
    attempts, files = [], []
    with simulation_slot():
        for row in plan["rows"]:
            profiles = []
            for i in (0,1):
                attempt = out/"stations"/f"{row['case']['id']}_{i}"
                profiles.append(sample(attempt,source,grid,plan["footprint"],row,i))
                files.append(attempt/"result.json")
            attempts.append(row|dict(probes=profiles,certified=all(p["status"]=="qualified" for p in profiles)))
    inputs = plan["inputs"] | fingerprints([out/"protocol.json",*files])
    for row in attempts:
        for probe in row["probes"]:
            inputs |= probe["inputs"]
    certified = [{k:r[k] for k in ("case","rank","proxy_worst_m")} for r in attempts if r["certified"]]
    counts = Counter(p["status"] for r in attempts for p in r["probes"])
    save(out/"verified_park_assay.json",dict(schema=SCHEMA,inputs=inputs, attempts=attempts,counts=counts,
         certified=certified, scope=plan["scope"]))
    print(json.dumps(dict(counts=counts,certified=certified)),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("survey","previous","output"):
        parser.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    parser.add_argument("--new-stops",type=int,default=4)
    args = parser.parse_args()
    assay(args.survey,args.previous,args.output,args.new_stops)
