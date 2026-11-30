"""Physically record correction labels from arm states visited by earlier VLA runs."""

import argparse
from contextlib import ExitStack
import math
import os
from pathlib import Path
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_dataset import read_windows
from ..parked_scene import FINGERS, JOINTS, MountedArm
from . import collect, continuous_orchard_live as live, orchard_physical_pick as physical
from .approach_capture import fingerprints, require_hashes
from .chain_oracle import frame_at_grasp
from .full_orchard_collect import add_fixed_parking
from .joint_stations import read, save
from .orchard_arm_clock_replay import clock_plugin, insert_clock, patched_arm_clock


REGION_Z = {"descent": (.56, .43, .32), "ascent": (.75, .83, .892)}
MAX_Z_MISS_M = .055
MAX_RECOVERY_START_JOINT_RAD = .018
MAX_RECOVERY_START_JAW_M = .0025
HORIZON = 16


def packets(runs, spec):
    selected, used, pins = [], set(), {}
    for region, run in runs:
        evidence = read(run/"protocol.json")
        result = read(run/"result.json")
        if (evidence["site"] != spec["site"] or not np.allclose(evidence["park"], spec["park"], rtol=0., atol=1e-6)
                or result["issued_chunks"] < 8 or result.get("tray") or not evidence.get("checkpoint")):
            raise ValueError("Only a recorded model deviation at the same original fruit can seed recovery")
        pins.update(fingerprints([run/"protocol.json", run/"result.json", run/"scene/vehicle.urdf"]))
        eligible = []
        for trace in sorted(run.glob("chunk_????.json")):
            audit = read(trace)
            if not audit.get("issued") or not audit.get("finished"):
                continue
            image = run/audit["observation"]
            if image != trace.with_suffix(".npz"):
                raise ValueError("Unexpected joint/image packet path")
            with np.load(image, allow_pickle=False) as raw:
                joints, pose = raw["joints"], raw["measured"]
                stamp = int(raw["sampled_ns"])
                if (joints.shape != (8,) or pose.shape != (8,) or not np.isfinite(np.r_[joints, pose]).all()
                        or raw["observations"].shape != (2, 3, 256, 256) or stamp != audit["stamp_ns"]):
                    raise ValueError("Motion packet disagrees with its continuous VLA receipt")
                eligible.append(dict(raw=image, trace=trace, joints=joints, tcp=pose, stamp=stamp))
        for desired in REGION_Z[region]:
            choices = [r for r in eligible if r["raw"] not in used and abs(r["tcp"][2]-desired) <= MAX_Z_MISS_M]
            if not choices:
                raise ValueError(f"Missing actual visited {region} packet near z={desired:.3f} m")
            row = min(choices, key=lambda r: abs(r["tcp"][2]-desired))
            used.add(row["raw"])
            pins.update(fingerprints([row["raw"], row["trace"]]))
            selected.append(row | dict(region=region))
    return selected, pins


def wait_sim(arm, seconds):
    import rclpy

    start = arm.get_clock().now().nanoseconds
    deadline = time.monotonic()+max(8., seconds*4.)
    while arm.get_clock().now().nanoseconds-start < round(seconds*1.e9):
        if time.monotonic() > deadline:
            raise TimeoutError("Recovery acquisition did not advance simulator time")
        rclpy.spin_once(arm, timeout_sec=.02)


def joints(arm):
    return np.array([arm.joints[name] for name in JOINTS+FINGERS])


def checked_jaw(arm, opening):
    from moveit_msgs.srv import GetStateValidity

    current = joints(arm)
    if not 0. <= opening <= .0089:
        raise ValueError("Unregistered jaw target")
    goal = current.copy()
    goal[-2:] = opening
    for waypoint in np.linspace(current, goal, num=13):
        request = GetStateValidity.Request(robot_state=arm.state(waypoint), group_name="arm")
        if not arm.call("/check_state_validity", GetStateValidity, request, timeout=3.).valid:
            raise RuntimeError("Recovery jaw opening/closing is not collision free")
    if np.max(np.abs(current[-2:]-opening)) > .00035:
        arm.fingers(opening)


def verified_pregrasp(arm, spec, model):
    from agribot_hil_apple.harvest import pose, world_to_base

    frame = arm.wait_observation()
    fruit = physical.same_fruit(frame, model)
    axis = np.asarray(fruit["stem_axis_in_base"])
    target = world_to_base(np.asarray(fruit["socket_in_world"]), frame["base_in_world"]) + spec["depth_m"]*axis
    shoulder = arm.fk(link="manipulator_link1").position
    direction, rotation = frame_at_grasp(target, np.array([shoulder.x, shoulder.y, shoulder.z]), axis, *spec["angles"])
    waypoint = target - .075*direction
    start = arm.state()
    try:
        goal = arm.ik(waypoint, rotation, start)
        arm.cartesian(goal, pose(target, rotation))
    except RuntimeError:
        endpoint = arm.ik(target, rotation, start)
        goal = arm.ik(waypoint, rotation, endpoint)
        arm.cartesian(goal, pose(target, rotation))
    position = [goal.joint_state.position[goal.joint_state.name.index(n)] for n in JOINTS]
    return waypoint, Rotation.from_quat(rotation), position


def record(arm, plant, execute, out, spec, model, sources):
    correction, results = physical.retime, []
    arm.transit_hold(False)
    arm.environment(arm.wait_observation())
    pregrasp, attitude, goal_joints = verified_pregrasp(arm, spec, model)

    def slowed(*args, **kwargs):
        return correction(*args, **(kwargs | dict(speed=.072, rotation_rate=.4)))

    for index, source in enumerate(sources):
        if index:
            arm.transit_hold(False)
        row = dict(source=str(source["raw"]), region=source["region"], original_stamp_ns=source["stamp"],
                   source_joints=source["joints"].tolist())
        start = arm.state()
        wanted = arm.state([*source["joints"][:6], *joints(arm)[-2:]])
        try:
            staged = arm.plan(start, wanted)
            arm.plan(wanted, arm.state([*goal_joints, *joints(arm)[-2:]]))
        except (RuntimeError, TimeoutError) as error:
            results.append(row | dict(status="staging_unavailable", error=str(error)))
            continue
        execute(arm, staged)
        opening = float(np.clip(source["joints"][-2:].mean(), 0., .0089))
        checked_jaw(arm, opening)
        packet = live.synchronized(arm, plant, arm.get_clock().now().nanoseconds)
        st, js, cameras, actual, pose, images = packet
        if (np.max(np.abs(actual[:6]-source["joints"][:6])) > MAX_RECOVERY_START_JOINT_RAD or
                abs(actual[-2:].sum()-source["joints"][-2:].sum()) > MAX_RECOVERY_START_JAW_M):
            results.append(row | dict(status="source_pose_not_reproduced", actual=actual.tolist()))
            checked_jaw(arm, .0089)
            continue
        folder = out/"episodes"/f"{spec['site']}_recovery_{index:02d}"
        folder.mkdir()
        np.savez_compressed(folder/"restaged_observation.npz", observations=images, measured=pose, joints=actual,
                            sampled_ns=st, joint_ns=js, camera_ns=cameras, instruction=live.INSTRUCTION)
        wait_sim(arm, .45)
        initiated = arm.get_clock().now().nanoseconds
        arm.event("recorded_recovery_began", region=source["region"], original_frontier=str(source["raw"]))
        checked_jaw(arm, .0089)
        start = arm.state()
        goal = arm.state([*goal_joints, *joints(arm)[-2:]])
        native = arm.plan(start, goal)
        with patch.object(physical, "retime", slowed):
            execute(arm, native)
        after = joints(arm)
        q, r = plant.pose(after[:6])
        xyz, ang = float(np.linalg.norm(q-pregrasp)), float((r*attitude.inv()).magnitude())
        if xyz > .012 or ang > .06 or np.linalg.norm(pose[:3]-q) < .065:
            raise RuntimeError("Corrective action did not reach the verified original pregrasp pose")
        completed = arm.get_clock().now().nanoseconds
        if physical.evidence(out/"stem_trace.jsonl", "break", model):
            raise RuntimeError("Unexpected detachment during the approach-only correction")
        wait_sim(arm, 2.0)
        arm.transit_hold(True)
        results.append(row | dict(status="captured", episode=folder.name, began_ns=initiated, completed_ns=completed,
            actual_start_joints=actual.tolist(), actual_start_pose=pose.tolist(), actual_end_joints=after.tolist(),
            goal_position_error_m=xyz, goal_orientation_error_rad=ang,
            improvement_m=float(np.linalg.norm(pose[:3]-pregrasp)-xyz)))
        arm.event("recorded_recovery_finished", episode=folder.name, position_error_m=xyz, orientation_error_rad=ang)
    return results


def run(reference, bench, fixed, down, up, output):
    import full_local as engine
    import rclpy

    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("96", "1"):
        raise RuntimeError("Recovery demonstrations are quarantined to the parked software-only orchard")
    spec = physical.witnessed_reference(reference, bench)
    rows, pins = packets((("descent", down), ("ascent", up)), spec)
    output.mkdir(parents=True, exist_ok=False)
    scene = output/"scene"
    info = engine.prepare(spec["source"], scene, True, park_pose=spec["park"], whole_task=True,
                          wood_cache=spec["wood"], paper_sites=[spec["site"]])
    trace = output/"stem_trace.jsonl"
    physical.mount_physics(scene, spec["physics"], trace, spec["grip_stiffness"])
    add_fixed_parking(scene/"world.sdf", fixed)
    insert_clock(scene, clock_plugin())
    urdf = scene/"vehicle.urdf"
    current_urdf = fingerprints([urdf])[str(urdf.resolve())]
    for archive in (down, up):
        if current_urdf != pins[str((archive/"scene/vehicle.urdf").resolve())]:
            raise ValueError("The mounted arm changed since the actual VLA visits")
    pins.update(spec["inputs"])
    pins.update(fingerprints([Path(__file__), fixed, clock_plugin(), scene/"world.sdf", urdf, scene/"rdk/mission.json"]))
    save(output/"registered.json", dict(site=spec["site"], park=spec["park"], inputs=pins,
        scope="Recovery-only offline teacher supervision; does not qualify an original-route pickup."))
    (output/"episodes").mkdir()
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    plant = MountedArm(ET.parse(urdf).getroot())
    model, = info["pickup_stops"][0]["target_models"]
    teacher = physical.teacher_class(engine, plant)
    with collect.simulation_slot(), ExitStack() as stack:
        rclpy.init(args=[])
        stack.callback(rclpy.try_shutdown)
        stack.enter_context(patched_arm_clock(engine))
        physical.bringup(engine, stack, scene, output)
        stack.enter_context(engine.navigation_bridge()).permit(False)
        stack.enter_context(physical.observe_dense(output))
        arm = live.observed_arm(engine)(scene/"rdk", output)
        stack.callback(arm.destroy_node)
        arm.report["fine_alignment"] = "Expert re-demonstration from actual VLA-visited postures"
        physical.wait_event(arm, trace, "anchored", model)
        base = arm.wait_observation()["base_in_world"]
        roll, pitch, yaw = Rotation.from_quat(base[3:]).as_euler("xyz")
        if (math.dist(base[:2], spec["park"][:2]) > .06 or abs(math.remainder(yaw-spec["park"][2], math.tau)) > .1
                or max(abs(roll), abs(pitch)) > .15):
            raise RuntimeError("Recovery vehicle is not parked at the actually visited original pose")
        arm.parking_fixture(True)
        results = record(arm, plant, teacher.execute, output, spec, model, rows)
        arm.stow()
        arm.transit_hold(True)
        arm.parking_fixture(False)
    for result in results:
        if result["status"] != "captured":
            continue
        tape = output/"continuous"/result["episode"]
        if read(tape/"recording.json")["terminal_hold_observed"] is not True:
            raise ValueError("A recovery recording did not observe its true terminal hold")
        windows, stats = read_windows(tape, HORIZON)
        allowed = [w for w in windows if result["began_ns"]-350_000_000 <= w.stamp_ns < result["completed_ns"]-350_000_000]
        if not allowed:
            raise ValueError("No causal continuous window witnessed the corrective movement")
        result.update(windows=len(allowed), statistics=stats)
        pins.update(fingerprints([tape/"recording.json", tape/"samples.jsonl", *(p for w in allowed for p in w.tracks)]))
    require_hashes(pins)
    save(output/"recorded_recoveries.json", dict(inputs=pins, cases=results,
        scope="Actual recovery supervision; excludes staging motion and does not count as pickup or a complete route."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "bench", "fixed", "down", "up", "output"):
        parser.add_argument("--"+name, type=lambda p: Path(p).resolve(), required=True)
    args = parser.parse_args()
    run(args.reference, args.bench, args.fixed, args.down, args.up, args.output)
