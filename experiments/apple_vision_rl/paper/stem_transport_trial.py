"""Capture native wrist views while approaching a stationary attached fruit."""

import argparse
from contextlib import ExitStack
import math
import os
from pathlib import Path

import numpy as np
import rclpy
from scipy.spatial.transform import Rotation

from full_local import prepare, start_stack
from task_vla_rollout import WholePick
from task_vla_wire import Action
from .approach_capture import require_hashes
from .approach_trial import snapshot
from .chain_sweep import PREGRASP_DISTANCE
from .contact_protocol import OPEN_M
from .contact_trial import ContactHarvester, add_validation_group, move
from .joint_stations import read, save
from .stem_match_plan import BRANCH_MATCH_M, branch_point, pivot, pose_gap
from .stem_match_trial import TreeFixture, refreshed_scene
from .stem_transport_capture import MID_M, PHASES, SCHEMA
from .stem_view_trial import light_private_world


def capture(pick, fixture, folder, name, dest, live, stamp):
    before = fixture.measure()
    observation = snapshot(pick,folder/(name+".npz"),dest,stamp)
    after = fixture.measure()
    prior,angle = pose_gap(before,after)
    if prior>.0005 or angle>.009 or pose_gap(before,live)[0]>.001 or observation["tcp_error_m"]>.002:
        raise ValueError("The fruit or wrist did not remain at the registered observation pose")
    return dict(observation=observation,fruit_in_world=before)


def collect(arm, manifest, job, root):
    base = arm.wait_observation()["base_in_world"]
    yaw = Rotation.from_quat(base[3:]).as_euler("xyz")[2]
    if math.dist(base[:2],job["park"][:2])>.06 or abs(math.remainder(yaw-job["park"][2],math.tau))>.1:
        raise RuntimeError("The instrumented base did not settle")
    targets = arm.candidates()
    if len(targets)!=1 or len(targets[0])!=1:
        raise RuntimeError("This collection requires a single registered attached fruit")
    pick = WholePick(arm,targets[0],"left",root/"unused_task")
    arm.parking_fixture(True)
    try:
        arm.transit_hold(False)
        arm.fingers(OPEN_M)
        pick.execute(Action.PREGRASP)
        fixture = TreeFixture(arm,pick.model)
        stem = manifest["fruit_socket_to_branch_m"][pick.model]
        axis = Rotation.from_quat(pick.q).apply([0.,1.,0.])
        world_axis = Rotation.from_quat(base[3:]).apply(axis)
        tip = branch_point(fixture.nominal,stem)
        rows,stamp = [],(-1,-1)
        for probe in job["probes"]:
            folder = root/f"probe_{probe['index']:02d}"
            folder.mkdir()
            frames,errors = {},{}
            target = pivot(fixture.nominal,stem,world_axis,probe["angle_deg"])
            live = fixture.reseat(target)
            if math.dist(tip,branch_point(live,stem))>BRANCH_MATCH_M:
                raise RuntimeError("The registered fruit moved off its branch")
            refreshed_scene(arm,pick)
            poses = (pick.target,pick.target+MID_M*pick.direction+probe["middle_jaw_mm"]*.001*axis,
                     pick.target+PREGRASP_DISTANCE*pick.direction+probe["terminal_jaw_mm"]*.001*axis)
            last_pose = pick.target
            for stage,dest in zip(PHASES,poses,strict=True):
                try:
                    move(arm,dest,pick.q)
                except (RuntimeError,ValueError,TimeoutError) as ex:
                    errors[stage] = f"motion: {ex}"
                    break
                last_pose = dest
                try:
                    data = capture(pick,fixture,folder,stage,dest,live,stamp)
                except (RuntimeError,ValueError,TimeoutError) as ex:
                    errors[stage] = f"sensor: {ex}"
                    continue
                stamp = data["observation"]["matched_ns"]
                frames[stage] = data
            row = dict(probe,frames=frames,errors=errors,stem_m=stem,model=pick.model)
            save(folder/"path.json",row)
            rows.append(row)
            arm.event("stem_along_approach",index=probe["index"],angle_deg=probe["angle_deg"],observed=list(frames))
            if last_pose is poses[2]:
                move(arm,poses[1],pick.q)
            move(arm,pick.target,pick.q)
            if any(abs(v*OPEN_M-OPEN_M)>.0004 for v in arm.opening()):
                arm.fingers(OPEN_M)
        fixture.reseat(fixture.nominal)
        return dict(job=job,model=pick.model,paths=len(rows),physical_can=False)
    finally:
        arm.destroy_subscription(pick.overview_sub)
        if pick.overview_depth_sub is not None:
            arm.destroy_subscription(pick.overview_depth_sub)
        arm.parking_fixture(False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--job",required=True)
    a = p.parse_args()
    plan = read(a.plan)
    if plan["schema"]!=SCHEMA or (os.environ.get("ROS_LOCALHOST_ONLY"),os.environ.get("ROS_DOMAIN_ID"))!=("1","96"):
        raise RuntimeError("The temporal experiment requires private loopback Gazebo")
    cat = read(Path(plan["catalogue"]))
    require_hashes(cat["fingerprints"])
    job, = (j for j in plan["jobs"] if j["id"]==a.job)
    root = a.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    scene = root/"scene"
    chain = dict(weights=plan["chain"],order="learned",budget=14,ik_sec=.32,plan_sec=.75,
                 overview_first=True,ik_priority=True)
    man = prepare(Path(cat["source"]),scene,True,job["park"],True,wood_cache=Path(cat["wood_cache"]),
                  paper_sites=[job["site"]],paper_chain=chain)
    model, = man["pickup_stops"][0]["target_models"]
    light_private_world(scene/"world.sdf",model,job)
    add_validation_group(scene/"rdk/arm_moveit.yaml")
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    rclpy.init()
    try:
        with ExitStack() as stack:
            start_stack(stack,scene,root,True)
            arm = ContactHarvester(scene/"rdk",root)
            try:
                save(root/"summary.json",collect(arm,man,job,root))
            finally:
                arm.destroy_node()
    finally:
        rclpy.try_shutdown()


if __name__=="__main__":
    main()
