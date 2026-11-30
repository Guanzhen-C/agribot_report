"""Development-only real closed-loop visual re-alignment at fixed simulated tilt."""

import argparse
from contextlib import ExitStack
import math
import os
from pathlib import Path

import numpy as np
import rclpy
from scipy.spatial.transform import Rotation

from agribot_hil_apple.harvest import Harvester
from full_local import prepare, start_stack
from task_vla_rollout import WholePick
from task_vla_wire import Action
from .approach_capture import require_hashes
from .approach_trial import snapshot
from .chain_sweep import PREGRASP_DISTANCE
from .contact_protocol import OPEN_M
from .contact_trial import add_validation_group, move
from .joint_stations import read, save
from .stem_center_line import MAX_SHIFT_M, MIN_IMPROVEMENT_M, estimate, proposed_shift
from .stem_match_plan import BRANCH_MATCH_M, RESET_HEIGHT_M, branch_point, comparable, pivot, pose_gap
from .stem_match_recovery import RetractingHarvester
from .stem_match_trial import TreeFixture, refreshed_scene


ORDER = ("unchanged","measured_correction","measured_correction","unchanged")
SCHEMA = "stem-wrist-closed-loop-development-v1"


def observe(pick, file, target, after):
    obs = snapshot(pick,file,target,after)
    with np.load(obs["path"],allow_pickle=False) as frame:
        line = estimate(frame["wrist_rgb"],frame["wrist_depth_m"])
        pose = frame["tcp_in_base"].tolist(),frame["base_in_world"].tolist()
    return obs,line,pose


def run_staged(arm, pick, fixture, job, output, stem, jaw, terminal):
    nominal = fixture.nominal
    tip = branch_point(nominal,stem)
    angled = pivot(nominal,stem,jaw,job["angle_deg"])
    reset = [nominal[0],nominal[1],nominal[2]+RESET_HEIGHT_M,*nominal[3:]]
    q = Rotation.from_quat(pick.q)
    outcomes, after, matched_pose = [],(-1,-1),None
    for name,i in zip(ORDER,range(len(ORDER)),strict=True):
        dest = output/f"trial_{i:02d}"
        dest.mkdir()
        actual = fixture.reseat(angled)
        if math.dist(branch_point(actual,stem),tip)>BRANCH_MATCH_M:
            raise RuntimeError("Stem tip is no longer on the registered branch")
        refreshed_scene(arm,pick)
        outcome = dict(method=name,stem_before=actual)
        try:
            move(arm,terminal,pick.q)
            original,line,measured = observe(pick,dest/"open_before.npz",terminal,after)
        except (RuntimeError,ValueError,TimeoutError) as error:
            outcome.update(reason=str(error))
            authorized = False
        else:
            after = original["matched_ns"]
            if matched_pose is None:
                matched_pose = measured
            authorized = comparable(*measured,*matched_pose) and original["tcp_error_m"]<.003
            outcome.update(initial=original,before_estimate=line)
        outcome["matched_initial_pose"] = bool(authorized)
        if authorized and name=="measured_correction":
            shift = proposed_shift(line)
            outcome["proposed_shift_m"] = shift
            authorized = shift is not None and abs(shift)>0.
            if authorized:
                target = terminal+q.apply([0.,shift,0.])
                try:
                    move(arm,target,pick.q)
                    sensed,rechecked,final = observe(pick,dest/"open_after.npz",target,after)
                except (RuntimeError,ValueError,TimeoutError) as error:
                    outcome.update(reason=str(error))
                    authorized = False
                else:
                    after = sensed["matched_ns"]
                    delta = q.inv().apply(np.subtract(final[0][:3],measured[0][:3])).tolist()
                    outcome.update(after=sensed,after_estimate=rechecked,actual_camera_based_shift_m=delta)
                    authorized = (rechecked["valid"] and abs(line["offset_m"])-abs(rechecked["offset_m"])>=MIN_IMPROVEMENT_M and
                                  abs(shift-delta[1])<.001 and abs(delta[1])<=MAX_SHIFT_M+.001 and sensed["tcp_error_m"]<.002)
        outcome["close_attempted"] = bool(authorized)
        if authorized:
            try:
                outcome.update(arm.measure_closure(pick.model,dest))
            except ValueError as error:
                outcome.update(label="closure_rejected",reason=str(error))
        else:
            outcome.update(label="abstained")
        outcome["stem_after"] = fixture.measure()
        outcome["attached_displacement_m"] = pose_gap(actual,outcome["stem_after"])[0]
        save(dest/"outcome.json",outcome)
        outcomes.append(outcome)
        if outcome["attached_displacement_m"]>.003:
            raise RuntimeError("A preceding closure altered the original attached target")
        fixture.reseat(reset,reset=True)
        refreshed_scene(arm,pick)
        move(arm,pick.target,pick.q)
        arm.fingers(OPEN_M)
        arm.event("stem_centerline_experiment",trial=i,method=name,depth_shift_m=outcome.get("proposed_shift_m"),result=outcome["label"])
    return outcomes


def collect(arm, manifest, job, output):
    base = arm.wait_observation()["base_in_world"]
    if math.dist(base[:2],job["park"][:2])>.06:
        raise RuntimeError("The registered development park was not reached")
    candidates = arm.candidates()
    if len(candidates)!=1 or len(candidates[0])!=1:
        raise RuntimeError("Only one registered fruit may be moved in the diagnostic")
    pick = WholePick(arm,candidates[0],"left",output/"unused_task_dir")
    arm.parking_fixture(True)
    try:
        arm.transit_hold(False)
        arm.fingers(OPEN_M)
        pick.execute(Action.PREGRASP)
        fixture = TreeFixture(arm,pick.model)
        stem = manifest["fruit_socket_to_branch_m"][pick.model]
        base = arm.wait_observation()["base_in_world"]
        q = Rotation.from_quat(pick.q)
        jaw = Rotation.from_quat(base[3:]).apply(q.apply([0.,1.,0.]))
        target = pick.target+PREGRASP_DISTANCE*pick.direction
        results = run_staged(arm,pick,fixture,job,output,stem,jaw,target)
        fixture.reseat(fixture.nominal)
        refreshed_scene(arm,pick)
        Harvester.stow(arm)
        return dict(physical_can=False,imitation_override="none: local controlled diagnostic; the VLA stack is unchanged",
                    site=job["site"],job=job,results=results)
    finally:
        arm.destroy_subscription(pick.overview_sub)
        if pick.overview_depth_sub is not None:
            arm.destroy_subscription(pick.overview_depth_sub)
        arm.parking_fixture(False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan","output"):
        p.add_argument("--"+name,type=Path,required=True)
    args = p.parse_args()
    plan = read(args.plan)
    if (plan["schema"]!=SCHEMA or plan["order"]!=list(ORDER) or
            os.environ.get("ROS_LOCALHOST_ONLY")!="1" or os.environ.get("ROS_DOMAIN_ID")!="96"):
        raise RuntimeError("This comparison needs the local simulator and exact experimental order")
    require_hashes(plan["inputs"])
    source = read(Path(plan["catalogue"]))
    require_hashes(source["fingerprints"])
    root = args.output.resolve()
    root.mkdir(exist_ok=False,parents=True)
    scene = root/"scene"
    job = plan["job"]
    chain = dict(weights=plan["chain"],order="learned",budget=14,ik_sec=.32,plan_sec=.75,overview_first=True,ik_priority=True)
    manifest = prepare(Path(source["source"]),scene,True,job["park"],True,wood_cache=Path(source["wood_cache"]),
                       paper_sites=[job["site"]],paper_chain=chain)
    add_validation_group(scene/"rdk/arm_moveit.yaml")
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    rclpy.init()
    try:
        with ExitStack() as stack:
            start_stack(stack,scene,root,True)
            arm = RetractingHarvester(scene/"rdk",root)
            try:
                save(root/"summary.json",collect(arm,manifest,job,root))
            finally:
                arm.destroy_node()
    finally:
        rclpy.try_shutdown()


if __name__=="__main__":
    main()
