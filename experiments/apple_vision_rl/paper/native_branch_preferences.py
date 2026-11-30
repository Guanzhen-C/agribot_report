"""Label native VLA training candidates with the untouched orchard MoveIt checker."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_joint_observation import index_frames
from ..continuous_time_scaling import compile_timed_prefix
from ..native_joint_chunk import NativeChunk
from ..native_joint_policy_wire import cert_solver
from ..orchard_overview_panorama import SCOPE
from . import continuous_orchard_live as live
from .approach_capture import fingerprints,require_hashes
from .joint_stations import read,save


KINDS = {"launch","approach","curved_approach"}


def examine(native,arm,bounds,state,actual,latent):
    from moveit_msgs.srv import GetStateValidity

    forecast,joints,_ = native.decode(state,latent)
    pairs = []

    def collision(point):
        req = GetStateValidity.Request(robot_state=arm.state(point),group_name="arm")
        reply = arm.call("/check_state_validity",GetStateValidity,req,timeout=3.)
        for c in reply.contacts:
            pairs.append(sorted((c.contact_body_1,c.contact_body_2)))
        return reply.valid

    error, path = None,None
    try:
        path = compile_timed_prefix(state[:8],forecast,1,1,actual,*bounds,
            cert_solver(state[:8],forecast,joints),collision,native.arm.pose)
    except (ValueError,RuntimeError) as exc:
        error = str(exc)
    return dict(latent=latent.tolist(),segments=len(path.segments) if path else 0,
                error=path.skipped if path else error,reported_objects=sorted(set(map(tuple,pairs))))


def scene_run(a):
    import full_local as engine
    import rclpy

    if ((os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1")
            or os.environ.get("ROS_DISCOVERY_SERVER")):
        raise RuntimeError("Counterfactual queries are private Gazebo/MoveIt checks, never HIL")
    truth = read(a.proof)
    require_hashes(truth["signed"])
    spec = live.witnessed_reference(Path(truth["reference"]),a.bench)
    site = spec["site"]
    if truth["site"]!=site or truth["offset"]!=[0.,0.,0.] or not np.allclose(truth["park"],spec["park"],rtol=0.,atol=1.e-6):
        raise ValueError("Use the exact registered demonstration stop")
    manifest, labels = a.data/"manifest.json",read(a.labels)
    doc = read(manifest)
    require_hashes(labels["inputs"])
    if Path(labels["source_manifest"])!=manifest or any(r["tree"]==truth["tree"] and r["split"]!="train" for r in doc["rows"]):
        raise ValueError("Do not label preferences on a held tree")
    with np.load(a.data/"actions.npz",allow_pickle=False) as root,np.load(labels["arrays"],allow_pickle=False) as label:
        states,eligible,targets = root["state"],label["eligible"],label["labels"]
    take = [i for i,r in enumerate(doc["rows"]) if r["scope"]==SCOPE and r["split"]=="train" and eligible[i]
            and r["tape"]==truth["episode"] and r["stage"] in KINDS]
    if len(take)<8:
        raise ValueError("Require sustained real panoramic approach before checking alternative prefixes")
    take = [take[i] for i in np.linspace(len(take)//3,len(take)-1,min(16,len(take)),dtype=int)]
    samples = index_frames(Path(truth["episode"])/"samples.jsonl")
    raw = a.proof.parent/"physical_pick.json"
    before = np.asarray(read(raw)["base_in_world"])
    a.output.mkdir(parents=True,exist_ok=False)
    scene = a.output/"scene"
    engine.prepare(spec["source"],scene,True,park_pose=spec["park"],whole_task=True,
                   wood_cache=spec["wood"],paper_sites=[site])
    live.mount_physics(scene,spec["physics"],a.output/"stem_trace.jsonl",spec["grip_stiffness"])
    live.add_fixed_parking(scene/"world.sdf",a.fixed_plugin)
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    filename = scene/"vehicle.urdf"
    bounds = live.limits(filename)
    native = NativeChunk(filename)
    signed = a.output/"branch_candidates.jsonl"
    pair_count = 0
    with ExitStack() as stack, signed.open("x",buffering=1) as file:
        rclpy.init(args=[])
        stack.callback(rclpy.try_shutdown)
        live.bringup(engine,stack,scene,a.output)
        stack.enter_context(engine.navigation_bridge()).permit(False)
        arm = live.observed_arm(engine)(scene/"rdk",a.output)
        stack.callback(arm.destroy_node)
        arm.parking_fixture(True)
        obs = arm.wait_observation()
        now = obs["base_in_world"]
        if (math.dist(before[:3],now[:3])>.005 or
                (Rotation.from_quat(before[3:]).inv()*Rotation.from_quat(now[3:])).magnitude()>.015):
            raise RuntimeError("The original RGB and the collision query are not at the same evidenced stop")
        arm.environment(obs)
        for i in take:
            teach = targets[i]
            measured = np.asarray(samples[doc["rows"][i]["time_ns"]]["measured_joints"],dtype=np.float64)
            if (not np.allclose(measured[:6],states[i,8:],rtol=0.,atol=1.e-7)
                    or abs(measured[6:].sum()-states[i,7])>1.e-7):
                raise ValueError("The exact grasp fingers and native RGB window do not match")
            allowed = examine(native,arm,bounds,states[i],measured,teach)
            if allowed["segments"]!=4:
                file.write(json.dumps(dict(row=i,positive=allowed,counterfactuals=[]))+"\n")
                continue
            alternatives = []
            for joint in (0,1,2,4):
                for delta in (-.55,.55):
                    candidate = teach.copy()
                    candidate[:3,joint] = np.clip(candidate[:3,joint]+delta,-1.,1.)
                    r = examine(native,arm,bounds,states[i],measured,candidate)
                    if r["segments"]==0 and r["error"]=="A retimed setpoint intersects the native collision scene" and any(
                            "orchard_branches" in pair for pair in r["reported_objects"]):
                        pair_count += 1
                    alternatives.append(r)
            file.write(json.dumps(dict(row=i,positive=allowed,counterfactuals=alternatives))+"\n")
    save(a.output/"evidence.json",dict(site=site,training_tree=truth["tree"],tested_anchors=len(take),
        branch_negative_pairs=pair_count,inputs=fingerprints([a.proof,raw,a.labels,manifest,filename,
        scene/"world.sdf",signed,Path(__file__)]),
        scope="No alternate joint trajectory is sent to Gazebo. Branch outcomes are checked, not executed."))
    print(json.dumps(dict(site=site,branch_negative_pairs=pair_count)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("proof","bench","fixed-plugin","data","labels","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    scene_run(p.parse_args())
