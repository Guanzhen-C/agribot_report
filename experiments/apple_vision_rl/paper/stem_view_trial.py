"""Acquire color/illumination-diverse stem views with the real local robot model."""

import argparse
from contextlib import ExitStack
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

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
from .stem_view_capture import SCHEMA


def light_private_world(path, model, job):
    if path.is_symlink() or path.name!="world.sdf":
        raise ValueError("Write only the generated private world")
    tree = ET.parse(path)
    world = tree.getroot().find("world")
    material = world.find(f"model[@name='{model}']/link/visual[@name='scanned_stem']/material")
    for key in ("diffuse","ambient"):
        material.find(key).text = " ".join(map(str,(*job["diffuse"],1.)))
    world.find("scene/ambient").text = " ".join(map(str,(*([job["ambient"]]*3),1.)))
    tree.write(path,encoding="utf-8")


def collect(arm, manifest, job, output):
    parked = arm.wait_observation()["base_in_world"]
    yaw = Rotation.from_quat(parked[3:]).as_euler("xyz")[2]
    if math.dist(parked[:2],job["park"][:2])>.06 or abs(math.remainder(yaw-job["park"][2],math.tau))>.10:
        raise RuntimeError("The private chassis did not reach its registered pose")
    candidates = arm.candidates()
    if len(candidates)!=1 or len(candidates[0])!=1:
        raise RuntimeError("This capture needs one catalogued model")
    pick = WholePick(arm,candidates[0],"left",output/"unused_task_dir")
    arm.parking_fixture(True)
    try:
        arm.transit_hold(False)
        arm.fingers(OPEN_M)
        pick.execute(Action.PREGRASP)
        fixture = TreeFixture(arm,pick.model)
        stem = manifest["fruit_socket_to_branch_m"][pick.model]
        jaw = Rotation.from_quat(pick.q).apply([0.,1.,0.])
        world_jaw = Rotation.from_quat(parked[3:]).apply(jaw)
        tip = branch_point(fixture.nominal,stem)
        terminal = pick.target+PREGRASP_DISTANCE*pick.direction
        angle, stamp, rows = None, (-1,-1), []
        for probe in job["probes"]:
            directory = output/f"probe_{probe['index']:02d}"
            directory.mkdir()
            wanted = probe["angle_deg"]
            if wanted!=angle:
                move(arm,pick.target,pick.q)
                live = fixture.reseat(pivot(fixture.nominal,stem,world_jaw,wanted))
                if math.dist(tip,branch_point(live,stem))>BRANCH_MATCH_M:
                    raise RuntimeError("The registered branch tip moved")
                refreshed_scene(arm,pick)
                angle = wanted
            target = terminal+.001*probe["jaw_mm"]*jaw
            row = dict(probe,model=pick.model)
            try:
                move(arm,pick.target+.001*probe["jaw_mm"]*jaw,pick.q)
                move(arm,target,pick.q)
                before = fixture.measure()
                obs = snapshot(pick,directory/"open.npz",target,stamp)
                stamp = obs["matched_ns"]
                after = fixture.measure()
                if (pose_gap(before,after)[0]>.0005 or pose_gap(before,live)[0]>.001 or
                        obs["tcp_error_m"]>.002 or math.dist(tip,branch_point(before,stem))>BRANCH_MATCH_M):
                    raise ValueError("Stem or TCP drifted while acquiring the RGB-D")
                row.update(status="observed",observation=obs,fruit_in_world=before,stem_m=stem)
            except (RuntimeError,ValueError,TimeoutError) as error:
                row.update(status="rejected",reason=str(error))
            save(directory/"record.json",row)
            rows.append(row)
            arm.event("stem_only_view",**probe,status=row["status"])
            move(arm,pick.target+.001*probe["jaw_mm"]*jaw,pick.q)
            move(arm,pick.target,pick.q)
        fixture.reseat(fixture.nominal)
        return dict(job=job,observed=sum(row["status"]=="observed" for row in rows),physical_can=False)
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
    args = p.parse_args()
    plan = read(args.plan)
    if (plan["schema"]!=SCHEMA or os.environ.get("ROS_LOCALHOST_ONLY")!="1" or
            os.environ.get("ROS_DOMAIN_ID")!="96"):
        raise RuntimeError("Use the isolated private simulator")
    catalogue = read(Path(plan["catalogue"]))
    require_hashes(catalogue["fingerprints"])
    output = args.output.resolve()
    output.mkdir(exist_ok=False)
    job, = (j for j in plan["jobs"] if j["id"]==args.job)
    scene = output/"scene"
    chain = dict(weights=plan["chain"],order="learned",budget=14,ik_sec=.32,plan_sec=.75,
                 overview_first=True,ik_priority=True)
    manifest = prepare(Path(catalogue["source"]),scene,True,job["park"],True,wood_cache=Path(catalogue["wood_cache"]),
                      paper_sites=[job["site"]],paper_chain=chain)
    model, = manifest["pickup_stops"][0]["target_models"]
    light_private_world(scene/"world.sdf",model,job)
    add_validation_group(scene/"rdk/arm_moveit.yaml")
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    rclpy.init()
    try:
        with ExitStack() as stack:
            start_stack(stack,scene,output,True)
            arm = ContactHarvester(scene/"rdk",output)
            try:
                save(output/"summary.json",collect(arm,manifest,job,output))
            finally:
                arm.destroy_node()
    finally:
        rclpy.try_shutdown()


if __name__=="__main__":
    main()
