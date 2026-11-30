"""Recheck unchanged model alternatives around a real wrist hard-stop, without motion."""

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
from .joint_stations import read,save


def stock_clearance(samples,bounds):
    arm = np.asarray(samples)[...,:6]
    return np.minimum(arm-bounds[0][:6],bounds[1][:6]-arm)


def terminal_banks(root,indices):
    protocol,outcome,lineage,base = [root/name for name in ("protocol.json","joint_state_trial.json",
        "native_joint_lineage.json","audit_actual_base_pose.json")]
    config,result,signed,park = map(read,(protocol,outcome,lineage,base))
    if (config["moveit_collision_mode"]!="enforce" or not config["actuator_limits_unchanged"] or
            not config["limits_and_moveit_unchanged"] or result["physically_gripped"] or result["physically_broken"] or
            result["error"]!="Joint state is outside the installed physical arm limits"):
        raise ValueError("Require an unchanged native run with an actual pre-contact joint boundary refusal")
    pins = config["inputs"] | result["inputs"] | signed["inputs"] | fingerprints([protocol,outcome,lineage,base])
    raw = root/"native_joint_requests.jsonl"
    requests = [json.loads(line) for line in raw.read_text().splitlines()]
    if len(requests)!=signed["certified_native_requests"]:
        raise ValueError("The requests must be the certified outputs of this checkpoint")
    groups,consumed = {},0
    for source in sorted(root.glob("chunk_????_candidates.json")):
        doc = read(source)
        number = int(source.name.split("_")[1])
        options = requests[consumed:consumed+doc["count"]]
        consumed += doc["count"]
        if number not in indices:
            continue
        if not np.array_equal([r["tcp_actions"] for r in options],doc["actions_before_dispatch"]):
            raise ValueError("The model bank differs from the recorded candidate order")
        joint_packet,command = (source.with_name(f"chunk_{number:04d}{ext}") for ext in (".npz",".json"))
        with np.load(joint_packet,allow_pickle=False) as f:
            measured,feedback,stamp = f["measured"],f["joints"],int(f["sampled_ns"])
        action = read(command)
        if (stamp!=doc["joint_observation"]["stamp_ns"] or not action["issued"] or
                not np.array_equal(doc["actions_before_dispatch"][doc["selected"]],action["actions"])):
            raise ValueError("The input, candidates and actual dispatch are not from the same VLA decision")
        groups[number] = (doc,options,measured,feedback,len(action["execution"]["segments"]))
        pins |= fingerprints([source,joint_packet,command])
    if consumed!=len(requests) or set(groups)!=set(indices):
        raise ValueError("All nominated groups must exist in the original command ledger")
    return groups,park["base_in_world"],pins | fingerprints([raw])


def rebuild(source,destination):
    (destination/"rdk").mkdir(parents=True)
    names = ("vehicle.urdf","rdk/mission.json","rdk/arm_moveit.yaml","rdk/arm_environment.json")
    for name in names:
        shutil.copyfile(source/name,destination/name)
    original = source/"world.sdf"
    tree = ET.parse(original)
    for i,elem in enumerate(tree.findall(".//trace")):
        elem.text = str(destination.parent/f"query_scene_trace_{i}.jsonl")
    tree.write(destination/"world.sdf",encoding="utf-8")
    return fingerprints([original,*(source/p for p in names)])


def run(a):
    import full_local as engine
    import rclpy
    from moveit_msgs.srv import GetStateValidity

    if ((os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1") or
            os.environ.get("ROS_DISCOVERY_SERVER")):
        raise RuntimeError("The branch audit may only query the isolated software simulator")
    groups,base,pins = terminal_banks(a.run,a.batch)
    scene,original = a.output/"scene",a.run/"scene"
    a.output.mkdir(parents=True,exist_ok=False)
    pins |= rebuild(original,scene) | fingerprints([Path(__file__)])
    require_hashes(pins)
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    model = NativeChunk(scene/"vehicle.urdf")
    bounds = live.limits(scene/"vehicle.urdf")
    poses = archive_fruit(original/"world.sdf")
    result = []
    with ExitStack() as stack:
        rclpy.init(args=[])
        stack.callback(rclpy.try_shutdown)
        live.bringup(engine,stack,scene,a.output)
        stack.enter_context(engine.navigation_bridge()).permit(False)
        arm = live.observed_arm(engine)(scene/"rdk",a.output)
        stack.callback(arm.destroy_node)
        observed = arm.wait_observation()
        found = {r["model"]:r for r in observed["fruits"]}
        if set(found)!=set(poses) or any(math.dist(p[:3],found[k]["socket_in_world"])>.004 or
                (Rotation.from_euler("xyz",p[3:]).inv()*Rotation.from_quat(found[k]["orientation_in_world"])).magnitude()>.06
                for k,p in poses.items()):
            raise ValueError("The original fruit geometry cannot be verified in the read-only reconstruction")
        arm.environment(observed|dict(base_in_world=base,fruits=[found[k]|dict(socket_in_world=p[:3].tolist(),
            orientation_in_world=Rotation.from_euler("xyz",p[3:]).as_quat().tolist()) for k,p in poses.items()]))
        for i,(doc,options,measured,feedback,target_steps) in sorted(groups.items()):
            checked,_ = normalize_feedback(feedback,*bounds[:2])
            scores = []
            for j,row in enumerate(options):
                path,actions = np.asarray(row["predicted_joints"]),np.asarray(row["tcp_actions"])
                check_certificate(model,np.r_[measured,feedback[:6]],actions,path)
                pairs,queries = set(),0

                def query(q):
                    nonlocal queries
                    request = GetStateValidity.Request(robot_state=arm.state(q),group_name="arm")
                    answer = arm.call("/check_state_validity",GetStateValidity,request,timeout=3.)
                    queries += 1
                    pairs.update(tuple(sorted((c.contact_body_1,c.contact_body_2))) for c in answer.contacts)
                    return answer.valid

                start_min = stock_clearance(checked,bounds).min()
                score = dict(candidate=j,original_choice=j==doc["selected"],segments=0)
                try:
                    timed = compile_timed_prefix(measured,actions,1,1,checked,*bounds,
                        cert_solver(measured,actions,path),query,model.arm.pose)
                except (ValueError,RuntimeError) as error:
                    score["deny"] = str(error)
                else:
                    score.update(segments=len(timed.segments),deny=timed.skipped,
                        minimum_rad=float(stock_clearance(timed.samples[1:],bounds).min()),
                        terminal_rad=float(stock_clearance(timed.samples[-1],bounds).min()))
                scores.append(score|dict(queries=queries,contact_pairs=sorted(pairs)))
            actual = scores[doc["selected"]]
            if actual["segments"]!=target_steps:
                raise ValueError("Reconstruction did not reproduce the original executed prefix")
            alternatives = [r["candidate"] for r in scores if not r["original_choice"] and r["segments"]>=target_steps
                            and r["minimum_rad"]>=min(.020,start_min)-1.e-7
                            and r["terminal_rad"]>=min(.020,start_min+.002)-1.e-7]
            result.append(dict(batch=i,starting_minimum_rad=float(start_min),original_segments=target_steps,
                               originally_selected=doc["selected"],qualified_alternatives=alternatives,forecasts=scores))
    if (a.output/"arm_commands.jsonl").exists():
        raise RuntimeError("A read-only candidate reconstruction must never publish arm commands")
    require_hashes(pins)
    save(a.output/"verified_limit_alternatives.json",dict(results=result,inputs=pins|fingerprints([
        scene/"world.sdf",scene/"rdk/arm_environment.json"]),scope="Unchanged original VLA candidates in MoveIt. No motion dispatched."))
    print(json.dumps([{k:v for k,v in row.items() if k!="forecasts"} for row in result]),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--batch",nargs="+",type=int,default=(33,34,35,53))
    run(p.parse_args())
