"""Software-only physical orchard checkout driven exclusively by continuous VLA chunks."""

import argparse
from collections import deque
from contextlib import ExitStack, contextmanager
import json
import math
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image as Pillow
from scipy.spatial.transform import Rotation

from ..capture_continuous_chunk import stamp_ns, vectors
from ..continuous_chunk import (EXECUTE_STEPS, MAX_CAMERA_AGE_NS, MAX_JOINT_AGE_NS, MAX_OBSERVATION_AGE_NS,
                                PERIOD_NS, causal_sample, camera_pair)
from ..continuous_execution import compile_prefix
from ..continuous_policy_wire import connect
from ..parked_scene import FINGERS, JOINTS, MountedArm
from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import add_fixed_parking, cargo_positions
from .joint_stations import read, save
from .orchard_mobile_reserved_parking import fixed as fixed_fixture
from .orchard_physical_pick import bringup, evidence, mount_physics, wait_event, witnessed_reference


DOMAIN = "97"
INSTRUCTION = "Pick a reachable apple by its stem, put it in the tray, and stow the arm."


class StalePolicyObservation(RuntimeError):
    """Fresh sensor data is needed before issuing a model command."""


def resize_rgb(array):
    frame = Pillow.fromarray(array)
    frame.thumbnail((256, 256), getattr(Pillow, "Resampling", Pillow).LANCZOS)
    canvas = Pillow.new("RGB", (256, 256))
    canvas.paste(frame, ((256-frame.width)//2, (256-frame.height)//2))
    return np.asarray(canvas).transpose(2, 0, 1)


def image_array(message):
    if message.encoding not in ("rgb8", "bgr8"):
        raise ValueError("Continuous actor accepts RGB camera images")
    img = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
    img = img[:, :3*message.width].reshape(message.height, message.width, 3)
    return img if message.encoding == "rgb8" else img[:, :, ::-1]


def observed_arm(engine):
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    class ObservedArm(engine.VisualHarvester):
        def __init__(self, scene, output):
            super().__init__(scene, output, None, 0.)
            self.measured = deque(maxlen=48)
            self.overview = deque(maxlen=16)
            self.create_subscription(Image, "/apple_rl/overview/image_raw", self.on_overview, qos_profile_sensor_data)
            self.report["fine_alignment"] = "Continuous SmolVLA only, no expert motion"

        def receive_joints(self, message):
            super().receive_joints(message)
            q = vectors(message.name, message.position)
            if q is not None and stamp_ns(message) > 0:
                self.measured.append((stamp_ns(message), q))

        def on_overview(self, message):
            if stamp_ns(message) > 0:
                self.overview.append((stamp_ns(message), message))

        parking_fixture = fixed_fixture

    return ObservedArm


def synchronized(arm, plant, minimum, *, target_view=None):
    import rclpy

    deadline = time.monotonic()+6.
    while time.monotonic() < deadline:
        rclpy.spin_once(arm, timeout_sec=.02)
        now = arm.get_clock().now().nanoseconds
        measured = causal_sample(arm.measured, now, MAX_JOINT_AGE_NS)
        if target_view is None:
            matched = camera_pair(now, arm.rgb_frames, arm.overview)
        else:
            wrist = causal_sample(arm.rgb_frames, now, MAX_CAMERA_AGE_NS)
            matched = (wrist,) if wrist is not None else None
        if now <= minimum or measured is None or matched is None or min(t for t, _ in matched) <= minimum:
            continue
        q = np.asarray(measured[1], dtype=float)
        xyz, r = plant.pose(q[:6])
        image_stamps = [t for t, _ in matched]
        views = [resize_rgb(image_array(message)) for _, message in matched]
        if target_view is not None:
            image_stamps.append(target_view[0])
            views.append(target_view[1])
        return now, measured[0], image_stamps, q, np.r_[xyz, r.as_quat(), q[6:].sum()], np.stack(views)
    raise TimeoutError("No source-stamped stationary wrist, overview and joint packet")


@contextmanager
def paused(arm):
    from std_srvs.srv import Empty

    arm.call("/pause_physics", Empty, Empty.Request(), timeout=6.)
    try:
        yield
    finally:
        arm.call("/unpause_physics", Empty, Empty.Request(), timeout=6.)


def limits(path):
    names = JOINTS+FINGERS
    joints = {joint.attrib["name"]: joint.find("limit") for joint in ET.parse(path).getroot().findall("joint")}
    return [np.asarray([float(joints[n].attrib[bound]) for n in names]) for bound in ("lower", "upper", "velocity")]


def dispatch(arm, plant, predict, bounds, previous, record, *, instruction=INSTRUCTION, retime=False,
             target_view=None):
    from moveit_msgs.srv import GetStateValidity

    t, joint_t, images_t, q, anchor, views = synchronized(arm, plant, previous, target_view=target_view)
    file = record.with_suffix(".npz")
    np.savez_compressed(file, observations=views, measured=anchor, joints=q, instruction=instruction,
                        sampled_ns=t, joint_ns=joint_t, camera_ns=images_t)
    audit = dict(stage="model_action_only", observation=file.name, stamp_ns=t, issued=False)
    started = time.monotonic()
    try:
        with paused(arm):
            if not arm.parking_engaged or arm.report.get("physical_can") is not False:
                raise RuntimeError("Refuse motion outside the private stopped simulator")
            now = arm.get_clock().now().nanoseconds
            if not 0 <= now-t <= MAX_OBSERVATION_AGE_NS:
                raise StalePolicyObservation("Acquisition exceeded the simulator observation age gate")
            current = np.array([arm.joints[n] for n in JOINTS+FINGERS])
            if (np.max(np.abs(current[:6]-q[:6])) > .006 or np.max(np.abs(current[6:]-q[6:])) > .00025):
                raise StalePolicyObservation("The physical state changed before the inference snapshot was frozen")
            actions = predict(views, anchor, instruction)
            audit["actions"] = actions.tolist()

            def ik(xyz, quaternion, seed):
                return plant.solve(xyz, Rotation.from_quat(quaternion), seed)

            def collision_free(row):
                request = GetStateValidity.Request(robot_state=arm.state(row), group_name="arm")
                return arm.call("/check_state_validity", GetStateValidity, request, timeout=3.).valid

            try:
                if retime:
                    from ..continuous_time_scaling import compile_timed_prefix

                    compiled = compile_timed_prefix(anchor, actions, t, now, current, *bounds, ik, collision_free, plant.pose)
                    positions, delays = compiled.samples, compiled.delays
                    audit["execution"] = dict(segments=compiled.segments, duration_sim_sec=float(delays.sum()),
                                              next_segment_refused=compiled.skipped)
                else:
                    positions, delays = compile_prefix(anchor, actions, t, now, current, *bounds, ik, collision_free)
            except (ValueError, RuntimeError) as refused:
                audit.update(refused=str(refused), wall_s=time.monotonic()-started)
                save(record, audit)
                return t, False
            arm.send_samples(JOINTS+FINGERS, positions, delays)
            audit.update(issued=True, checked_servo_points=len(positions), wall_s=time.monotonic()-started)
        duration = float(delays.sum()) if retime else EXECUTE_STEPS * PERIOD_NS / 1.e9
        arm.wait_joint_goal(dict(zip(JOINTS, positions[-1, :6], strict=True)), .15 + duration)
        audit["finished"] = True
    except Exception as error:
        audit.update(finished=False, error=str(error), wall_s=time.monotonic()-started)
        raise
    finally:
        if not record.exists():
            save(record, audit)
    return t, True


def custody(arm, model, trace, status):
    from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningScene

    gripped = evidence(trace, "established_grip", model)
    detached = evidence(trace, "break", model)
    if detached is not None and "break" not in status:
        if not (gripped and gripped["sim_s"] < detached["sim_s"] and detached["left"] and detached["right"]):
            raise RuntimeError("Actual opposed contact did not precede stem break")
        status.update(grip=gripped, **{"break":detached})
        arm.report["held_fruit"] = model
        arm.attach_planning_object(model)  # Planning-scene update only, not physical attachment.
    released = None
    if detached and "released" not in status:
        with trace.open() as stream:
            released = next((row for row in (json.loads(line) for line in stream if line.endswith("\n"))
                if row.get("fruit") == model and row.get("event") == "opened_grip"
                and row["stem_broken"] and row["sim_s"] > detached["sim_s"]), None)
    if released is not None:
        scene = PlanningScene()
        scene.robot_state.attached_collision_objects = [AttachedCollisionObject(
            link_name="manipulator_gripper_shell", object=CollisionObject(id=model, operation=CollisionObject.REMOVE))]
        arm.apply_scene(scene)
        arm.report.pop("held_fruit", None)
        status["released"] = released
        arm.environment(arm.wait_observation())
    if "released" in status and arm.get_clock().now().nanoseconds/1.e9 > status["released"]["sim_s"]+1.:
        observed = arm.wait_observation()
        if not status["tray"] or observed["stamp"]-status["tray"][-1]["observation"] >= .16:
            position, = cargo_positions(observed, [model])
            if position["inside_tray"]:
                status["tray"].append(dict(observation=observed["stamp"], **position))
            else:
                status["tray"].clear()


def stable_tray(positions):
    return len(positions) >= 5 and max(math.dist(row["center_in_base"], positions[-1]["center_in_base"])
                                    for row in positions[-5:]) < .010


def run(args):
    import full_local as engine
    import rclpy

    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (DOMAIN, "1"):
        raise ValueError("No deployment or hardware: use only private software domain 97")
    spec = witnessed_reference(args.reference, args.bench)
    choices = read(args.fit)["results"]
    checkpoint = Path(choices["native_flow"]["weights"])
    checkpoint_hash = choices["native_flow"]["weights_sha256"]
    root, report = args.output, dict(status="not_completed", issued_chunks=0, rejected_chunks=0, tray=[])
    root.mkdir(parents=True, exist_ok=False)
    scene, trace = root/"scene", root/"stem_trace.jsonl"
    configuration = engine.prepare(spec["source"], scene, True, park_pose=spec["park"], whole_task=True,
        wood_cache=spec["wood"], paper_sites=[spec["site"]])
    mount_physics(scene, spec["physics"], trace, spec["grip_stiffness"])
    add_fixed_parking(scene/"world.sdf", args.fixed_plugin)
    model, = configuration["pickup_stops"][0]["target_models"]
    urdf = scene/"vehicle.urdf"
    plant = MountedArm(ET.parse(urdf).getroot())
    pins = spec["inputs"] | fingerprints([args.fit, args.fixed_plugin, Path(__file__), scene/"world.sdf",
        scene/"rdk/mission.json", Path(connect.__code__.co_filename), Path(compile_prefix.__code__.co_filename)])
    require_hashes(pins | {str(checkpoint):checkpoint_hash})
    save(root/"protocol.json", dict(site=spec["site"], park=spec["park"], checkpoint=str(checkpoint),
        inputs=pins | {str(checkpoint):checkpoint_hash}, task=INSTRUCTION, actor_inputs=["wrist RGB","chassis RGB","measured TCP","text"],
        scope="Parked software trial. Simulator pauses for computation; no hardware or scripted arm actions."))
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    with ExitStack() as stack:
        rclpy.init(args=[])
        stack.callback(rclpy.try_shutdown)
        predicted = stack.enter_context(connect(checkpoint, root/"continuous_actor.log", checkpoint_hash))
        bringup(engine, stack, scene, root)
        stack.enter_context(engine.navigation_bridge()).permit(False)
        arm = observed_arm(engine)(scene/"rdk", root)
        stack.callback(arm.destroy_node)
        try:
            wait_event(arm, trace, "anchored", model)
            arm.wait_joint_goal(dict(zip(JOINTS, engine.STOW[:6], strict=True)), .65)
            observed = arm.wait_observation()
            base = observed["base_in_world"]
            roll, pitch, yaw = Rotation.from_quat(base[3:]).as_euler("xyz")
            if (math.dist(base[:2], spec["park"][:2]) > .06 or abs(math.remainder(yaw-spec["park"][2],math.tau)) > .10
                    or max(abs(roll),abs(pitch)) > .15):
                raise RuntimeError("The live orchard did not settle at the signed parked position")
            arm.parking_fixture(True)
            arm.transit_hold(False)
            arm.environment(arm.wait_observation())
            t, consecutive = -1, 0
            bounds = limits(urdf)
            for i in range(args.chunks):
                custody(arm, model, trace, report)
                if stable_tray(report["tray"]) and all(abs(arm.joints[n]-goal) < .02
                                                       for n,goal in zip(JOINTS,engine.STOW[:6],strict=True)):
                    report.update(status="closed_loop_complete", stow_verified=True)
                    arm.transit_hold(True)
                    break
                t, ok = dispatch(arm, plant, predicted, bounds, t, root/f"chunk_{i:04d}.json")
                if ok:
                    report["issued_chunks"] += 1
                    consecutive = 0
                else:
                    report["rejected_chunks"] += 1
                    consecutive += 1
                    if consecutive >= 3:
                        report["status"] = "no_safe_model_prefix"
                        break
        except (ValueError, RuntimeError, TimeoutError) as error:
            report.update(status="stopped", error=str(error))
        finally:
            save(root/"result.json", report)
            print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("reference", "bench", "fit", "fixed-plugin", "output"):
        p.add_argument("--"+field, type=lambda v: Path(v).resolve(), required=True)
    p.add_argument("--chunks", type=int, default=128, metavar="1..300")
    ns = p.parse_args()
    if not 1 <= ns.chunks <= 300:
        p.error("--chunks must be between 1 and 300")
    run(ns)
