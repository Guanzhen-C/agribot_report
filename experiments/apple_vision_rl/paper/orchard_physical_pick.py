"""Run a parked original-orchard expert pickup without fruit attach/detach services."""

import argparse
from contextlib import ExitStack, contextmanager
import json
import math
import os
from pathlib import Path
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from ..capture_continuous_chunk import Recorder
from ..continuous_teacher_timing import retime
from ..parked_scene import MountedArm
from . import collect
from .approach_capture import fingerprints, require_hashes
from .orchard_stem_break_bench import element


def read(path):
    return json.loads(path.read_text())


def witnessed_reference(accepted_path, bench_path):
    run = accepted_path.parents[2]
    route = read(run.parent / "verified_snapshot.json")
    episode, bench = read(accepted_path), read(bench_path)
    site = episode["site"]
    if not any(p["run"] == str(run) and p["state"] == "complete_route" and site in p["picks"]
               and [w["waypoint"] for w in p["waypoint_passes"]] == list(range(1, 24)) for p in route["passes"]):
        raise ValueError("Use a verified original fruit and a recorded stopped base pose")
    if not bench["all_pass"] or bench["grip_stiffness_n_m"] <= 0.:
        raise ValueError("A passing native contact and retention assay is required")
    archive = read(run / "capture_protocol.json")
    plan = Path(archive["plan"])
    source = Path(read(plan)["source"])
    wood, = (Path(p) for p in archive["inputs"] if Path(p).name == "orchard_wood_mesh.json")
    plugin, = (Path(p) for p in bench["inputs"] if Path(p).name == "libapple_research_stem_break.so")
    harvest = accepted_path.with_name("harvest.json")
    events = read(harvest)["events"]
    model = episode["model"]
    angle, = [(row["azimuth_rad"], row["elevation_rad"]) for row in events
              if row["event"] == "candidate_checked" and row["model"] == model and row["status"] == "reachable"]
    depth = next((row["grasp_from_socket_m"] for row in events if row["event"] == "paper_stem_position_nominated"
                  and row["model"] == model), .020)
    x, y, _, *q = episode["actual_base_in_world"]
    yaw = float(Rotation.from_quat(q).as_euler("xyz")[-1])
    inputs = fingerprints([Path(__file__), accepted_path, bench_path, run.parent / "verified_snapshot.json",
                           harvest, wood, plan, source / "world.sdf", source / "vehicle.sdf", source / "vehicle.urdf"])
    inputs.update(bench["inputs"])
    inputs.update(episode["inputs"])
    require_hashes(inputs)
    return dict(site=site, park=[x, y, yaw], angles=angle, depth_m=depth, wood=wood, source=source,
                physics=plugin, grip_stiffness=bench["grip_stiffness_n_m"], inputs=inputs)


def mount_physics(scene, plugin, trace, stiffness, *, tcp_z_m=None, contact_custody=False):
    path = scene / "world.sdf"
    document = ET.parse(path)
    world = document.find("world")
    ext = element(world, "plugin", name="research_breakable_stem", filename=str(plugin))
    element(ext, "trace", str(trace))
    element(ext, "grip_stiffness_n_m", str(stiffness))
    if tcp_z_m is not None:
        element(ext, "tcp_z_m", str(tcp_z_m))
    if contact_custody:
        element(ext, "contact_custody", "true")
    for model in world.findall("model"):
        if model.attrib["name"].startswith("harvest_apple_"):
            element(ext, "fruit_model", model.attrib["name"])
    document.write(path, encoding="utf-8")


def bringup(engine, stack, scene, output):
    stack.enter_context(engine.gazebo(scene, output / "gazebo.log"))
    for name in ("fruit_observer", "arm_servo"):
        stack.enter_context(engine.managed(name, ["/usr/bin/python3", "-m", f"agribot_hil_apple.{name}"], output))
    stack.enter_context(engine.managed("robot_state_publisher", ["ros2", "run", "robot_state_publisher",
        "robot_state_publisher", str(scene / "vehicle.urdf"), "--ros-args", "-p", "use_sim_time:=true"], output))
    stack.enter_context(engine.managed("move_group", [os.environ["APPLE_RL_MOVE_GROUP"], "--ros-args", "--params-file",
        str(scene / "rdk/arm_moveit.yaml")], output))
    # The world plugin owns the fruit anchors; never run the legacy attachment bootstrap here.


@contextmanager
def observe_dense(output, recorder_factory=Recorder):
    from rclpy.executors import SingleThreadedExecutor

    archive = output / "continuous"
    archive.mkdir()
    observer = recorder_factory(output, archive)
    executor = SingleThreadedExecutor()
    executor.add_node(observer)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        yield observer
    finally:
        executor.shutdown()
        thread.join(timeout=3.)
        observer.finish(False)
        observer.destroy_node()


def evidence(path, name, model):
    if path.is_file():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("event") == name and row.get("fruit") == model:
                return row
    return None


def wait_event(arm, trace, name, model, deadline=8.):
    import rclpy

    end = time.monotonic() + deadline
    while time.monotonic() < end:
        row = evidence(trace, name, model)
        if row is not None:
            return row
        rclpy.spin_once(arm, timeout_sec=.03)
    raise RuntimeError(f"No {name} from the physical stem plugin")


def same_fruit(observation, model):
    return next(fruit for fruit in observation["fruits"] if fruit["model"] == model)


def teacher_class(engine, schema):
    from agribot_hil_apple.harvest import resample

    class MeasuredTeacher(engine.VisualHarvester):
        def execute(self, trajectory):
            if list(trajectory.joint_names) != engine.JOINTS:
                raise ValueError("Expected the original Lite6 controller joint order")
            self.wait_observation()
            samples, delays, duration, audit = retime(trajectory, resample, schema.pose)
            self.event("continuous_teacher_rate_check", **audit)
            self.send_samples(engine.JOINTS, samples, delays)
            self.wait_joint_goal(dict(zip(engine.JOINTS, samples[-1], strict=True)), duration + .15)

    return MeasuredTeacher


def traction_displacement(axis, approach, mode):
    axis = np.asarray(axis, dtype=float)
    if axis.shape != (3,) or not np.isfinite(axis).all() or not .99 < np.linalg.norm(axis) < 1.01:
        raise ValueError("Use the original measured unit stem axis")
    if mode == "axial":
        # Preserve bilateral contact while the closed pads move along the stem.
        return -.0065 * axis
    if mode != "bend":
        raise ValueError("Unknown expert traction motion")
    tangent = approach - float(approach @ axis)*axis
    if np.linalg.norm(tangent) < 1.e-4:
        raise ValueError("The original approach cannot define a lateral bending motion")
    return -.008 * tangent / np.linalg.norm(tangent)


def run_pick(arm, model, trace, angles, depth, pull_mode):
    import rclpy
    from agribot_hil_apple.harvest import pose, world_to_base
    from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, PlanningScene
    from shape_msgs.msg import SolidPrimitive
    from .chain_oracle import frame_at_grasp

    observed = arm.wait_observation()
    arm.environment(observed)
    fruit = same_fruit(observed, model)
    axis = np.asarray(fruit["stem_axis_in_base"])
    target = world_to_base(np.asarray(fruit["socket_in_world"]), observed["base_in_world"]) + depth*axis
    shoulder = arm.fk(link="manipulator_link1").position
    direction, orientation = frame_at_grasp(target, np.array([shoulder.x, shoulder.y, shoulder.z]), axis, *angles)
    start = arm.state()
    pregrasp = target - .075*direction
    try:
        ik = arm.ik(pregrasp, orientation, start)
        approach = arm.cartesian(ik, pose(target, orientation))
    except RuntimeError:
        goal = arm.ik(target, orientation, start)
        ik = arm.ik(pregrasp, orientation, goal)
        approach = arm.cartesian(ik, pose(target, orientation))
    arm.execute(arm.plan(start, ik))
    arm.execute(approach)
    arm.close_on_stem(model)
    grip = wait_event(arm, trace, "established_grip", model)

    current = arm.fk()
    xyz = np.array([current.position.x, current.position.y, current.position.z])
    traction = traction_displacement(axis, direction, pull_mode)
    arm.event("expert_traction_motion", mode=pull_mode, displacement_m=traction.tolist())
    arm.execute(arm.cartesian(arm.state(), pose(xyz+traction, orientation)))
    brk = wait_event(arm, trace, "break", model)
    if not (brk["left"] and brk["right"] and brk["sim_s"] > grip["sim_s"]):
        raise RuntimeError("The recorded fruit detachment did not follow actual opposed-pad contact")
    arm.report["held_fruit"] = model
    arm.attach_planning_object(model)
    arm.retreat_held(model)
    arm.move_to_tray(model)
    arm.fingers(.0089)
    opened = wait_event(arm, trace, "opened_grip", model)
    if opened["stem_broken"] is not True or opened["sim_s"] <= brk["sim_s"]:
        raise RuntimeError("The fruit was not carried by the grip until deliberate jaw opening")
    scene = PlanningScene()
    scene.robot_state.attached_collision_objects = [AttachedCollisionObject(
        link_name="manipulator_gripper_shell", object=CollisionObject(id=model, operation=CollisionObject.REMOVE))]
    arm.apply_scene(scene)
    samples = []
    deadline = time.monotonic() + 18.
    while time.monotonic() < deadline:
        current = arm.get_clock().now().nanoseconds/1.e9
        if current < opened["sim_s"] + 1. or (samples and current - samples[-1][0] < .16):
            rclpy.spin_once(arm, timeout_sec=.03)
            continue
        observed = arm.wait_observation()
        fruit = same_fruit(observed, model)
        absolute = np.asarray(fruit["socket_in_world"]) + Rotation.from_quat(fruit["orientation_in_world"]).apply([0., 0., -.032])
        center = world_to_base(absolute, observed["base_in_world"])
        x, y, z = center
        if -.15 < x < .03 and abs(y) < .14 and .22 < z < .32:
            samples.append((current, center.tolist()))
            if len(samples) >= 5 and max(math.dist(p[1], samples[-1][1]) for p in samples[-5:]) < .010:
                arm.report.pop("held_fruit")
                arm.report["harvested"].append(model)
                arm.event("fruit_deposited_in_physics", model=model, center_in_base=center.tolist())
                arm.environment(arm.wait_observation())
                # Preserve the deposited fruit as a real obstacle for the stowing motion.
                cargo = CollisionObject(id=model, operation=CollisionObject.ADD,
                                        primitives=[SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[.035])],
                                        primitive_poses=[pose(center)])
                cargo.header.frame_id = "base_link"
                scene = PlanningScene()
                scene.robot_state.attached_collision_objects = [AttachedCollisionObject(
                    link_name="base_link", object=cargo, touch_links=["base_link"])]
                arm.apply_scene(scene)
                arm.stow()
                return dict(grip=grip, break_event=brk, opening=opened, tray_positions=samples[-5:])
        else:
            samples.clear()
    raise RuntimeError("Fruit did not remain in the physical tray after opening")


def run(accepted_path, bench_path, output, pull_mode):
    import full_local as engine
    import rclpy

    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("96", "1"):
        raise RuntimeError("Physical-stem pilot is strictly loopback-only research simulation on domain 96")
    spec = witnessed_reference(accepted_path, bench_path)
    output.mkdir(parents=True, exist_ok=False)
    scene, trace = output / "scene", output / "stem_trace.jsonl"
    scene_info = engine.prepare(spec["source"], scene, True, park_pose=spec["park"], whole_task=True,
                                wood_cache=spec["wood"], paper_sites=[spec["site"]])
    mount_physics(scene, spec["physics"], trace, spec["grip_stiffness"])
    (output / "episodes" / spec["site"]).mkdir(parents=True)
    model, = scene_info["pickup_stops"][0]["target_models"]
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    schema = MountedArm(ET.parse(scene / "vehicle.urdf").getroot())
    spec["inputs"].update(fingerprints([scene / "world.sdf", scene / "rdk/mission.json"]))
    (output / "physical_trial_plan.json").write_text(json.dumps(dict(
        pull_mode=pull_mode, site=spec["site"], inputs=spec["inputs"], park=spec["park"], angle=spec["angles"],
        grasp_depth_m=spec["depth_m"]), indent=2) + "\n")
    with collect.simulation_slot(), ExitStack() as stack:
        rclpy.init(args=[])
        stack.callback(rclpy.try_shutdown)
        bringup(engine, stack, scene, output)
        stack.enter_context(engine.navigation_bridge()).permit(False)
        stack.enter_context(observe_dense(output))
        arm = teacher_class(engine, schema)(scene / "rdk", output, None, 0.)
        stack.callback(arm.destroy_node)
        try:
            wait_event(arm, trace, "anchored", model)
            arm.wait_joint_goal(dict(zip(engine.JOINTS + engine.FINGERS, engine.STOW, strict=True)), .5)
            base = arm.wait_observation()["base_in_world"]
            roll, pitch, yaw = Rotation.from_quat(base[3:]).as_euler("xyz")
            if (math.dist(base[:2], spec["park"][:2]) > .06 or abs(math.remainder(yaw-spec["park"][2], math.tau)) > .10
                    or max(abs(roll), abs(pitch)) > .15):
                raise RuntimeError("Parked base failed the existing original-pose checks")
            arm.parking_fixture(True)
            arm.transit_hold(False)
            result = run_pick(arm, model, trace, spec["angles"], spec["depth_m"], pull_mode)
            arm.transit_hold(True)
            arm.parking_fixture(False)
        finally:
            arm.output.write_text(json.dumps(arm.report, indent=2) + "\n")
    require_hashes(spec["inputs"])
    (output / "physical_pick.json").write_text(json.dumps(dict(
        scope="Parked expert replay with measured grasp; not a 23-point episode or a learned-policy run",
        site=spec["site"], model=model, base_in_world=base, pull_mode=pull_mode, inputs=spec["inputs"],
        evidence=fingerprints([trace, output / "harvest.json", output / "arm_commands.jsonl", output / "physical_trial_plan.json"]),
        **result), indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "bench", "output"):
        p.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--pull-mode", choices=("bend", "axial"), default="bend")
    args = p.parse_args()
    run(args.reference, args.bench, args.output, args.pull_mode)
