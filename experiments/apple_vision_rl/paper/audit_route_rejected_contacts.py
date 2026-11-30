"""Re-query exact rejected VLA forecasts in an isolated archive scene; never execute them."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_time_scaling import compile_timed_prefix
from ..native_joint_chunk import NativeChunk
from ..native_joint_policy_wire import cert_solver,check_certificate
from . import continuous_orchard_live as live
from .approach_capture import fingerprints,require_hashes
from .archived_branch_preferences import archive_fruit
from .continuous_sim_finger_roundoff import normalize_feedback
from .full_orchard_collect import SITE
from .joint_stations import read,save


def run(a):
    import full_local as engine
    import rclpy
    from moveit_msgs.srv import GetStateValidity

    if ((os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1")
            or os.environ.get("ROS_DISCOVERY_SERVER")):
        raise RuntimeError("This counterfactual is strictly local Gazebo/MoveIt and never publishes motor commands")
    if not SITE.fullmatch(a.site):
        raise ValueError("Use an unchanged original orchard fruit identity")
    mission,proof = (a.run/name for name in ("capture_protocol.json","verified_route_vla.json"))
    common,route = read(mission),read(proof)
    require_hashes(common["inputs"]|route["inputs"])
    stop = a.run/"episodes"/a.site
    result = read(stop/"route_stop_result.json")
    last = sorted(stop.glob("chunk_????_candidates.json"))[-1]
    raw = last.with_name(last.name.replace("_candidates.json",".npz"))
    rejected = read(last)
    if (rejected["selected"] is not None or result["status"]=="closed_loop_complete" or
            {r.get("rejected") for r in rejected["collision"]}!={"A retimed setpoint intersects the native collision scene"}
            or len(rejected["collision"])!=rejected["count"]):
        raise ValueError("Require a terminal all-candidate native collision refusal from a finished route")
    with np.load(raw,allow_pickle=False) as doc:
        measured,actual = doc["measured"],doc["joints"]
        if int(doc["sampled_ns"])!=rejected["joint_observation"]["stamp_ns"]:
            raise ValueError("The candidates came from a different feedback packet")
    original = a.run/"scene"
    map_mesh = stop/"arm_environment.json"
    base = result["parked_base_in_world"]
    pins = fingerprints([mission,proof,stop/"route_stop_result.json",last,raw,map_mesh,original/"world.sdf",
                         original/"vehicle.urdf",original/"rdk/arm_moveit.yaml",Path(__file__)])
    a.output.mkdir(parents=True,exist_ok=False)
    scene = a.output/"scene"
    (scene/"rdk").mkdir(parents=True)
    for name in ("mission.json","arm_moveit.yaml"):
        shutil.copyfile(original/"rdk"/name,scene/"rdk"/name)
    shutil.copyfile(map_mesh,scene/"rdk/arm_environment.json")
    shutil.copyfile(original/"vehicle.urdf",scene/"vehicle.urdf")
    tree = ET.parse(original/"world.sdf")
    world = tree.find("world")
    trace = world.find("plugin[@name='research_breakable_stem']/trace")
    trace.text = str(a.output/"archived_stems.jsonl")
    tree.write(scene/"world.sdf",encoding="utf-8")
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    model = NativeChunk(scene/"vehicle.urdf")
    bounds = live.limits(scene/"vehicle.urdf")
    checked,_ = normalize_feedback(actual,*bounds[:2])
    packet = np.r_[measured,actual[:6]]
    fixed_fruits = archive_fruit(original/"world.sdf")
    results = []
    with ExitStack() as stack:
        rclpy.init(args=[])
        stack.callback(rclpy.try_shutdown)
        live.bringup(engine,stack,scene,a.output)
        stack.enter_context(engine.navigation_bridge()).permit(False)
        arm = live.observed_arm(engine)(scene/"rdk",a.output)
        stack.callback(arm.destroy_node)
        seen = arm.wait_observation()
        detected = {r["model"]:r for r in seen["fruits"]}
        if set(detected)!=set(fixed_fruits) or any(math.dist(p[:3],detected[k]["socket_in_world"])>.004 for k,p in fixed_fruits.items()):
            raise ValueError("Archived original fruit positions cannot be confirmed by the native simulator")
        scene_packet = seen|dict(base_in_world=base,fruits=[detected[k]|dict(socket_in_world=p[:3].tolist(),
            orientation_in_world=Rotation.from_euler("xyz",p[3:]).as_quat().tolist()) for k,p in fixed_fruits.items()])
        arm.environment(scene_packet)
        for i,(prediction,certificate) in enumerate(zip(rejected["actions_before_dispatch"],rejected["native_joints"],strict=True)):
            actions,joints = np.asarray(prediction),np.asarray(certificate)
            check_certificate(model,packet,actions,joints)
            pairs = set()
            count = 0

            def check(point):
                nonlocal count
                query = GetStateValidity.Request(robot_state=arm.state(point),group_name="arm")
                response = arm.call("/check_state_validity",GetStateValidity,query,timeout=3.)
                count += 1
                pairs.update(tuple(sorted((c.contact_body_1,c.contact_body_2))) for c in response.contacts)
                return response.valid

            try:
                path = compile_timed_prefix(measured,actions,1,1,checked,*bounds,
                           cert_solver(measured,actions,joints),check,model.arm.pose)
            except (ValueError,RuntimeError) as error:
                reason,count_segments = str(error),0
            else:
                reason,count_segments = path.skipped,len(path.segments)
            results.append(dict(candidate=i,native_queries=count,collision_pairs=sorted(pairs),
                                error=reason,segments=count_segments))
    require_hashes(pins)
    reproduced = sum(row["segments"]==0 and row["error"]=="A retimed setpoint intersects the native collision scene" for row in results)
    save(a.output/"native_rejection_diagnostics.json",dict(results=results,reproduced=reproduced,inputs=pins|
         fingerprints([scene/"world.sdf",scene/"rdk/arm_environment.json"]),
         scope="Offline native scene reconstruction only. No forecast was physically dispatched."))
    print(json.dumps(dict(reproduced=reproduced,results=results)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--output",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--site",required=True)
    run(p.parse_args())
