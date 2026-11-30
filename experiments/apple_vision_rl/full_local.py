"""Run Car0's orchard task with a live wrist policy in isolated Gazebo."""

import argparse
from collections import deque
from contextlib import ExitStack, contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Bool
from tf2_ros import TransformBroadcaster
import yaml

from agribot_hil_apple.arm_preflight import FINGERS, JOINTS, STOW
from agribot_hil_apple.harvest import Harvester, pose
from agribot_hil_apple.mission import Mission, ResourceSampler
from agribot_hil_apple.navigation import Navigator
from camera_sync import fresh_pair
from gazebo_video import camera_pose, mount_spectator, record_video
from orchard_data import PAPER_OVERVIEW_POSE, local_wood_mesh, look_at_pair, paper_targets, promote_fruit
from parked_scene import OFFSETS_MM, VIEW_DISTANCE, mount_camera, words
from simulate import SIM_PLUGINS, gazebo, nsec, save_image, stop_group
from sim_feedback import ArmFeedback, BaseFeedback
from task import COMMIT, MAX_ACTIONS, STAGE_ACTIONS, depth_observation
from task_vla_rollout import WholePick
from task_vla_wire import OVERVIEW_POSE, STATE_DIMS as TASK_SCHEMAS, mount_overview
from vla_wire import INSTRUCTION, SmolVLAClient, connect_vla


PHASE = "software-only; gazebo pose for nav; static map; no CAN/X5/Orin"
BASE_TRUTH = "/apple_rl/base/ground_truth"
DRIVE = "/apple_rl/base/cmd_vel"
NAV_CMD = "/hil/navigation/cmd_vel"
DRIVE_PLUGIN = "libagribot_ackermann_mppi_drive.so"
EXTRA_PLUGINS = {DRIVE_PLUGIN, "libgazebo_link_attacher.so", "libagribot_hil_gripper_hold.so"}


def prepare(source, scene, arm_only, park_pose=None, whole_task=False, task_pair=None, background=(),
            camera_origin=None, wood_cache=None, video=False, gui=False, paper_sites=None, paper_direction=None,
            paper_chain=None, extra_wood_margin=0.):
    scene.mkdir()
    rdk = scene / "rdk"
    rdk.mkdir()
    manifest = json.loads((source / "rdk/mission.json").read_text())
    manifest.update(can_required_for_motion=False, hpm6750_enabled=False,
                    can_topology="none: local ROS to Gazebo drive", scope=PHASE,
                    simulation_rmw=os.environ.get("RMW_IMPLEMENTATION"))
    for name in ("arm_moveit.yaml", "map.yaml", "map.pgm"):
        (rdk / name).symlink_to(source / "rdk" / name)
    urdf = source / "vehicle.urdf"
    (scene / "vehicle.urdf").symlink_to(urdf)

    world_tree = ET.parse(source / "world.sdf")
    world = world_tree.getroot().find("world")
    if wood_cache is not None:
        mesh = local_wood_mesh(world, wood_cache, park_pose, extra_wood_margin)
        (rdk / "arm_environment.json").write_text(json.dumps(mesh))
        manifest["training_wood_source"] = str(wood_cache.resolve())
    else:
        (rdk / "arm_environment.json").symlink_to(source / "rdk/arm_environment.json")
    if background or paper_sites:
        mesh = json.loads((rdk / "arm_environment.json").read_text())["vertices_in_world"]
        bounds = [(min(axis), max(axis)) for axis in zip(*mesh)]
        if paper_sites:
            task_pair = paper_targets(world, manifest, paper_sites, bounds)
            manifest["paper_target_site"] = paper_sites[0]
            manifest["paper_context_site"] = paper_sites[1] if len(paper_sites) == 2 else None
            if paper_direction is not None:
                manifest["paper_direction_rad"] = paper_direction
            if paper_chain is not None:
                manifest["paper_chain"] = paper_chain
        else:
            added = promote_fruit(world, manifest, background, bounds, training_stem=.07 if wood_cache else None)
            task_pair = task_pair or added
    if task_pair is not None:
        expected = len(paper_sites) if paper_sites else 2
        if (len(task_pair) != expected or len(set(task_pair)) != expected or
                not all(1 <= number <= len(manifest["apples"]) for number in task_pair)):
            raise ValueError("Training targets must have distinct, existing fruit indices")
        manifest["pickup_stops"] = [{"park": park_pose,
                                     "target_models": [f"harvest_apple_{i}" for i in task_pair]}]
        camera = OVERVIEW_POSE if camera_origin is None else (*camera_origin, *OVERVIEW_POSE[3:])
        manifest["task_overview_pose"] = (PAPER_OVERVIEW_POSE if paper_sites else
                                         look_at_pair(manifest, task_pair, park_pose, camera))
    (rdk / "mission.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # Leave rendering and feedback headroom during interactive runs.
    world.find("physics/real_time_update_rate").text = "1000" if gui or paper_sites else "1800"
    spawn = manifest["spawn"]
    if arm_only:
        x, y, yaw = park_pose if park_pose is not None else manifest["park"]
        spawn = [x, y, spawn[2], yaw]
    x, y, z, yaw = spawn
    if gui and arm_only:
        world.find("gui/camera/pose").text = words(camera_pose((x, y, yaw)))
    vehicle = ET.parse(source / "vehicle.sdf").getroot().find("model")
    ET.SubElement(vehicle, "pose").text = words([x, y, z, 0., 0., yaw])
    for link in vehicle.findall("link"):
        for sensor in list(link.findall("sensor")):
            if sensor.get("type") != "contact":
                link.remove(sensor)
    drive = vehicle.find(f"plugin[@filename='{DRIVE_PLUGIN}']")
    drive.find("cmd_vel_topic").text = DRIVE
    drive.find("odom_topic").text = BASE_TRUTH
    mount_camera(vehicle.find("link[@name='manipulator_gripper_shell']"))
    if whole_task:
        mount_overview(vehicle.find("link[@name='base_link']"), manifest.get("task_overview_pose", OVERVIEW_POSE),
                       depth=bool((paper_chain or {}).get("overview_first")))
    world.append(vehicle)
    if video:
        mount_spectator(world, (x, y, yaw))
    for plugin in world.iter("plugin"):
        if plugin.get("filename") not in SIM_PLUGINS | EXTRA_PLUGINS:
            raise ValueError(f"Unexpected plugin in local experiment: {plugin.get('filename')}")
    world_tree.write(scene / "world.sdf", encoding="utf-8")

    nav = yaml.safe_load((source / "rdk/nav2.yaml").read_text())
    nav["controller_server"]["ros__parameters"]["odom_topic"] = BASE_TRUTH
    for name in ("global_costmap", "local_costmap"):
        # This first integration tests the existing static orchard map, not lidar or localization.
        costmap = nav[name][name]["ros__parameters"]
        costmap["plugins"].remove("stvl_layer")
        costmap.pop("stvl_layer")
    (rdk / "nav2.yaml").write_text(yaml.safe_dump(nav, sort_keys=False))
    return manifest


@contextmanager
def managed(name, command, out, env=None):
    with (out / f"{name}.log").open("w") as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                 start_new_session=True)
        try:
            yield child
        finally:
            stop_group(child)


class SimNavigation(Node):
    def __init__(self, trace=None):
        super().__init__("apple_rl_gazebo_navigation")
        self.allowed = False
        self.short_owner = False
        self.drive_lock = threading.Lock()
        self.feedback_lock = threading.Lock()
        self.feedback = None
        self.arm_feedback = self.hold_feedback = None
        self.clock_ns = 0
        self.trace = trace
        self.last_trace_ns = None
        self.nav_command = self.drive_command = (0., 0.)
        self.tf = TransformBroadcaster(self)
        self.ready = self.create_publisher(Bool, "/apple_rl/base/ready", 1)
        self.pose = self.create_publisher(Odometry, "/apple_rl/base/map_pose", 10)
        self.drive = self.create_publisher(Twist, DRIVE, 1)
        self.create_subscription(Odometry, BASE_TRUTH, self.on_odometry, qos_profile_sensor_data)
        self.create_subscription(Clock, "/clock", self.on_clock,
                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.create_subscription(JointState, "/joint_states", self.on_joints, qos_profile_sensor_data)
        self.create_subscription(Bool, "/hil/gripper/transit_hold/status", self.on_hold,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(Twist, NAV_CMD, self.on_command, 1)

    def on_clock(self, msg):
        with self.feedback_lock:
            self.clock_ns = nsec(msg.clock)

    def sample(self):
        with self.feedback_lock:
            return self.feedback, self.clock_ns

    def transit_feedback(self):
        with self.feedback_lock:
            return self.arm_feedback, self.hold_feedback

    def on_joints(self, msg):
        positions = dict(zip(msg.name, msg.position))
        if not all(name in positions for name in JOINTS+FINGERS):
            return
        state = ArmFeedback(nsec(msg.header.stamp), time.monotonic(), tuple(positions[j] for j in JOINTS))
        with self.feedback_lock:
            if self.arm_feedback is None or state.stamp_ns > self.arm_feedback.stamp_ns:
                self.arm_feedback = state

    def on_hold(self, msg):
        with self.feedback_lock:
            self.hold_feedback = (msg.data, time.monotonic())

    def on_odometry(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        stamp = nsec(msg.header.stamp)
        feedback = BaseFeedback(stamp, time.monotonic(), (p.x, p.y, p.z, q.x, q.y, q.z, q.w),
                                (msg.twist.twist.linear.x, msg.twist.twist.angular.z))
        with self.feedback_lock:
            self.feedback = feedback
            clock_ns = self.clock_ns
        msg.header.frame_id = "map"
        transform = TransformStamped(header=msg.header, child_frame_id="base_link")
        transform.transform.translation.x = p.x
        transform.transform.translation.y = p.y
        transform.transform.translation.z = p.z
        transform.transform.rotation = msg.pose.pose.orientation
        self.tf.sendTransform(transform)
        self.pose.publish(msg)
        self.ready.publish(Bool(data=True))
        if self.trace is not None:
            if self.last_trace_ns is None or stamp-self.last_trace_ns >= 100_000_000:
                self.last_trace_ns = stamp
                with self.drive_lock:
                    row = dict(sim_time_sec=stamp/1e9, pose=feedback.pose, measured_twist=feedback.twist,
                               source_clock_sec=clock_ns/1e9, receipt_wall_sec=feedback.received_at,
                               permitted=self.allowed, nav_command=self.nav_command, drive_command=self.drive_command,
                               drive_source="short" if self.short_owner else "nav")
                self.trace.write(json.dumps(row)+"\n")

    def on_command(self, msg):
        with self.drive_lock:
            self.nav_command = (msg.linear.x, msg.angular.z)
            if self.short_owner:
                return
            self.drive_command = self.nav_command if self.allowed else (0., 0.)
            self.drive.publish(msg if self.allowed else Twist())

    def permit(self, allowed):
        with self.drive_lock:
            if allowed and self.short_owner:
                raise RuntimeError("Native drive cannot start during an exclusive short leg")
            self.allowed = allowed
            if not allowed:
                self.drive_command = (0., 0.)
                self.drive.publish(Twist())

    @contextmanager
    def short_drive(self):
        with self.drive_lock:
            if self.allowed or self.short_owner:
                raise RuntimeError("Another controller owns the Gazebo drive")
            self.short_owner = True
        try:
            yield self.short_command
        finally:
            with self.drive_lock:
                self.allowed = self.short_owner = False
                self.drive_command = (0., 0.)
                self.drive.publish(Twist())

    def short_command(self, vx, wz):
        with self.drive_lock:
            if not self.short_owner:
                raise RuntimeError("Short command without exclusive ownership")
            msg = Twist()
            msg.linear.x, msg.angular.z = vx, wz
            self.allowed = True
            self.drive_command = (vx, wz)
            self.drive.publish(msg)


@contextmanager
def navigation_bridge(trace=None):
    node = SimNavigation(trace)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        yield node
    finally:
        node.permit(False)
        executor.shutdown()
        thread.join(timeout=3.)
        node.destroy_node()


def vector(point):
    return np.array([point.x, point.y, point.z])


class VisualHarvester(Harvester):
    def __init__(self, scenario, output, policy, test_offset):
        super().__init__(scenario, output / "harvest.json")
        self.policy, self.test_offset, self.output_dir = policy, test_offset, output
        self.rgb, self.depth = None, None
        self.rgb_frames, self.depth_frames = deque(maxlen=12), deque(maxlen=12)
        self.create_subscription(Image, "/apple_rl/wrist/image_raw", self.on_rgb, qos_profile_sensor_data)
        self.create_subscription(Image, "/apple_rl/wrist/depth/image_raw", self.on_depth, qos_profile_sensor_data)
        self.vla = isinstance(policy, SmolVLAClient)
        alignment = ("scripted demonstration collection" if policy is None else
                     "SmolVLA wrist RGB-D + language + finger state" if self.vla else
                     "wrist depth features and frozen PPO")
        self.report.update(planner="Local MoveIt2 KDL + OMPL RRTConnect",
            object_pose_source="Gazebo for coarse staging, collision scene and outcome checks",
            fine_alignment=alignment, physical_can=False)
        if self.vla:
            self.report["vla"] = policy.metadata

    def on_rgb(self, message):
        self.rgb = message
        self.rgb_frames.append((nsec(message.header.stamp), message))

    def on_depth(self, message):
        self.depth = message
        self.depth_frames.append((nsec(message.header.stamp), message))

    def fresh_wrist(self, match_view=None):
        stamp = self.get_clock().now().nanoseconds
        deadline = time.monotonic() + 8.
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.03)
            pair = fresh_pair(self.rgb_frames, self.depth_frames, stamp, match_depth=match_view)
            if pair is None:
                continue
            self.rgb, self.depth, depth_stamp = pair
            if self.rgb.encoding not in ("rgb8", "bgr8") or self.depth.encoding != "32FC1":
                raise ValueError("Unexpected wrist RGB-D encoding")
            rgb = np.frombuffer(self.rgb.data, dtype=np.uint8).reshape(self.rgb.height, self.rgb.step)
            rgb = rgb[:, :self.rgb.width*3].reshape(self.rgb.height, self.rgb.width, 3)
            if self.rgb.encoding == "bgr8":
                rgb = rgb[:, :, ::-1]
            dtype = ">f4" if self.depth.is_bigendian else "<f4"
            depth = np.frombuffer(self.depth.data, dtype=dtype).reshape(self.depth.height, self.depth.step//4)
            return rgb, depth[:, :self.depth.width], depth_stamp
        self.event("post_motion_camera_timeout", after_ns=stamp, clock_ns=self.get_clock().now().nanoseconds,
                   rgb_frame_stamps=[t for t, _ in self.rgb_frames], depth_frame_stamps=[t for t, _ in self.depth_frames],
                   requires_overview=match_view is not None)
        raise TimeoutError("No synchronized post-motion camera frames")

    def send_samples(self, names, samples, delays):
        super().send_samples(names, samples, delays)
        entry = dict(sim_time_ns=self.get_clock().now().nanoseconds, joint_names=list(names),
                     positions=np.asarray(samples).tolist(), delays_sec=np.asarray(delays).tolist())
        with (self.output_dir / "arm_commands.jsonl").open("a") as stream:
            stream.write(json.dumps(entry) + "\n")

    def wait_joint_goal(self, target, sim_duration):
        try:
            super().wait_joint_goal(target, sim_duration)
        except TimeoutError:
            self.event("joint_goal_timeout", target=target,
                       measured={name: self.joints.get(name) for name in target},
                       observed_base=(self.observation or {}).get("base_in_world"))
            raise

    def opening(self):
        return [float(self.joints[name])/.0089 for name in FINGERS]

    def stem_matches(self, model, since=0.):
        now = self.get_clock().now().nanoseconds/1e9
        return {i: [(stamp, pair) for stamp, pair in self.contacts[i]
                    if since <= stamp and now-stamp < 1.
                    and any(model+"::fruit::grasp_stem" in name for name in pair)] for i in (1, 2)}

    @staticmethod
    def stem_pair_present(matches):
        return any(abs(t1-t2) <= .15 for t1, _ in matches[1] for t2, _ in matches[2])

    def close_on_stem(self, model):
        self.contacts = {1: [], 2: []}
        close_stamp = self.get_clock().now().nanoseconds/1e9
        # Loaded fingers need not reach their unloaded target.
        joints = [self.joints[name] for name in JOINTS]
        target = [*joints, .0013, .0013]
        ramp = np.linspace([*joints, *(self.joints[name] for name in FINGERS)], target, 41)
        self.send_samples(JOINTS+FINGERS, ramp, np.r_[np.full(40, .02), 0.])
        deadline = time.monotonic() + 5.
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.03)
            matches = self.stem_matches(model, close_stamp)
            if self.stem_pair_present(matches):
                self.event("stem_contacts_confirmed", model=model, contacts=matches,
                           source=self.report["fine_alignment"])
                return close_stamp
        self.fingers(.0089)
        raise RuntimeError("Visual approach did not yield simultaneous stem contact on both fingers")

    def record_grid(self, center, lateral, q, directory):
        depths, openings = [], []
        for index, mm in enumerate(OFFSETS_MM):
            if index:
                self.execute(self.cartesian(self.state(), pose(center+.001*mm*lateral, q)))
            rgb, depth, _ = self.fresh_wrist()
            save_image(directory / f"wrist_{int(mm):+03d}.png", rgb)
            depths.append(depth.astype(np.float16))
            openings.append(self.opening())
        self.execute(self.cartesian(self.state(), pose(center, q)))
        return dict(offsets=OFFSETS_MM, depth_m=np.stack(depths), openings=openings)

    def align(self, selected, lateral, q, model, directory):
        offset = self.test_offset
        for index in range(MAX_ACTIONS):
            rgb, depth, stamp = self.fresh_wrist()
            frame = directory / f"wrist_{index:02d}.png"
            save_image(frame, rgb)
            if self.vla:
                inputs = frame.with_suffix(".npz")
                evidence = self.policy.predict(rgb, depth, self.opening(), inputs)
                action = evidence.pop("action")
                evidence.update(policy="SmolVLA", model_input=str(inputs.relative_to(self.output_dir)),
                                accepted=evidence["margin"] >= self.policy.metadata["min_margin"])
            else:
                observation = depth_observation(depth)
                action = int(self.policy.predict(observation, deterministic=True)[0])
                evidence = dict(policy="PPO", observation=observation.tolist(), accepted=True)
            self.event("visual_policy_step", model=model, step=index, depth_stamp_ns=stamp,
                       joint_positions=dict(self.joints), action=action,
                       image=str(frame.relative_to(self.output_dir)), instruction=INSTRUCTION, **evidence)
            if not evidence["accepted"]:
                raise RuntimeError("SmolVLA action confidence too low; no action executed")
            if action == COMMIT:
                return selected
            offset += .002 * STAGE_ACTIONS[action]
            if abs(offset) > .0121:
                raise RuntimeError("Wrist policy left its validated lateral action range")
            selected += .002 * STAGE_ACTIONS[action] * lateral
            self.execute(self.cartesian(self.state(), pose(selected, q)))
        raise RuntimeError("Wrist policy did not commit to a grasp")

    def pick(self, candidate, stow_after=True):
        fruit, _, _, prepose = candidate
        model = fruit["model"]
        q = [prepose.orientation.x, prepose.orientation.y, prepose.orientation.z, prepose.orientation.w]
        rotation = Rotation.from_quat(q)
        direction, lateral = rotation.apply([0., 0., 1.]), rotation.apply([0., 1., 0.])
        # The baseline candidate uses 35 mm pregrasp; present the trained 75 mm wrist view.
        center = vector(prepose.position) - (VIEW_DISTANCE - .035) * direction
        offset = .001*OFFSETS_MM[0] if self.policy is None else self.test_offset
        selected = center + offset*lateral
        stage = self.ik(selected, q, self.state())
        self.event("visual_pregrasp", model=model, injected_lateral_offset_mm=offset*1000)
        self.execute(self.plan(self.state(), stage))
        directory = self.output_dir / model
        directory.mkdir()
        demo = None
        if self.policy is None:
            demo = self.record_grid(center, lateral, q, directory)
            selected = center
        else:
            selected = self.align(selected, lateral, q, model, directory)

        self.execute(self.cartesian(self.state(), pose(selected+VIEW_DISTANCE*direction, q)))
        self.close_on_stem(model)
        if demo is not None:
            # Only label closure after physically verifying the centered sample.
            np.savez_compressed(directory / "wrist.npz", **demo, bilateral=OFFSETS_MM == 0)
        self.transfer_fixture(model)
        self.report["held_fruit"] = model
        self.event("stem_detached_from_tree", model=model)
        self.attach_planning_object(model)
        self.retreat_held(model)
        self.deposit(model)
        self.report.pop("held_fruit")
        self.report["harvested"].append(model)
        self.event("fruit_deposited", model=model)
        if stow_after:
            self.stow()


class TaskHarvester(VisualHarvester):
    def __init__(self, scenario, output, policy, test_offset, side):
        super().__init__(scenario, output, policy, test_offset)
        self.side, self.task_completed = side, False
        self.task_manifest = json.loads((scenario / "mission.json").read_text())
        self.overview_pose = self.task_manifest.get("task_overview_pose", OVERVIEW_POSE)
        self.task_sites = self.task_manifest.get("training_fruit_sites", {})
        self.report["fine_alignment"] = ("MoveIt whole-task demonstration" if policy is None
                                         else "SmolVLA whole-task action policy")

    def candidates(self, models=None, maximum=None):
        if models is None:
            models = set(self.task_manifest["pickup_stops"][0]["target_models"])
        solo = self.task_manifest.get("paper_target_site") and self.task_manifest.get("paper_context_site") is None
        return [frozenset(models)] if len(models) == (1 if solo else 2) else []

    def pick(self, candidate, stow_after=True):
        WholePick(self, candidate, self.side, self.output_dir / "whole_task").run()
        self.task_completed = True

    def stow(self):
        if not self.task_completed or any(abs(self.joints[n]-v) > .02 for n, v in zip(JOINTS, STOW)):
            raise RuntimeError("Whole-task policy did not leave the arm stowed; no scripted fallback")


class LocalMission(Mission):
    def __init__(self, scenario, output, bridge, policy, test_offset, task_side=None):
        self.scenario, self.output, self.bridge = scenario, output, bridge
        self.manifest = json.loads((scenario / "mission.json").read_text())
        self.navigator = Navigator()
        self.harvester = (TaskHarvester(scenario, output, policy, test_offset, task_side)
                          if task_side is not None else VisualHarvester(scenario, output, policy, test_offset))
        self.started, self.resources = time.monotonic(), ResourceSampler()
        self.report = dict(status="initializing", executed=False, scope=PHASE, physical_can=False,
                           manifest=self.manifest, events=[], navigation=[])

    def navigate(self, phase, points):
        arm = self.harvester
        arm.wait_observation()
        if arm.parking_engaged or arm.transit_status is not True or any(
                abs(arm.joints[name]-value) > .02 for name, value in zip(JOINTS, STOW)):
            raise RuntimeError("Navigation not authorized: release the parking fixture and stow the arm first")
        self.bridge.permit(True)
        try:
            super().navigate(phase, points)
        finally:
            self.bridge.permit(False)

    def arm_test(self, fruit, preview=None):
        arm = self.harvester
        observation = arm.wait_observation()
        if self.manifest.get("paper_target_site"):
            base = observation["base_in_world"]
            parked = self.manifest["pickup_stops"][0]["park"]
            roll, pitch, yaw = Rotation.from_quat(base[3:]).as_euler("xyz")
            yaw_error = math.remainder(yaw-parked[2], math.tau)
            xy_error = math.dist(base[:2], parked[:2])
            z_error = base[2]-self.manifest["spawn"][2]
            arm.event("paper_parking_observed", requested_xy_yaw=parked, base_in_world=base,
                      xy_error_m=xy_error, yaw_error_rad=yaw_error, z_error_m=z_error)
            # Spawn Z includes drop clearance; measure the final settled base rather than matching spawn Z.
            if (not np.isfinite(base).all() or xy_error > .06 or abs(yaw_error) > .10 or
                    abs(z_error) > .25 or max(abs(roll), abs(pitch)) > .15):
                raise RuntimeError("Gazebo did not settle at the requested research parking pose")
        arm.parking_fixture(True)
        try:
            if preview is not None:
                preview()
            arm.transit_hold(False)
            models = None if isinstance(arm, TaskHarvester) else {f"harvest_apple_{fruit}"}
            candidates = arm.candidates(models=models, maximum=1)
            if not candidates:
                raise RuntimeError("No collision-checked coarse staging pose")
            arm.pick(candidates[0])
            arm.transit_hold(True)
            status = "demonstration_captured" if arm.policy is None else "parked_arm_test_succeeded"
            self.report.update(status=status, harvested=arm.report["harvested"])
            arm.report["status"] = status
        finally:
            if arm.parking_engaged and not arm.report.get("held_fruit"):
                arm.parking_fixture(False)


def start_stack(stack, scene, out, arm_only, nav_lifecycle=True, map_file=None):
    _, env = stack.enter_context(gazebo(scene, out / "gazebo.log"))
    python = "/usr/bin/python3"
    for name in ("fruit_observer", "arm_servo"):
        stack.enter_context(managed(name, [python, "-m", f"agribot_hil_apple.{name}"], out))
    stack.enter_context(managed("robot_state_publisher", ["ros2", "run", "robot_state_publisher",
        "robot_state_publisher", str(scene / "vehicle.urdf"), "--ros-args", "-p", "use_sim_time:=true"], out))
    moveit = os.environ.get("APPLE_RL_MOVE_GROUP")
    if not moveit:
        raise RuntimeError("Use run_full_local.sh with a local MoveIt install")
    stack.enter_context(managed("move_group", [moveit, "--ros-args", "--params-file",
        str(scene / "rdk/arm_moveit.yaml")], out))
    with (out / "bootstrap.log").open("w") as log:
        subprocess.run([python, "-m", "agribot_hil_apple.bootstrap"], stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=75)
    if arm_only:
        return env
    config = str(scene / "rdk/nav2.yaml")
    for package, executable, extra in (
            ("nav2_map_server", "map_server", ["-p", f"yaml_filename:={map_file or scene / 'rdk/map.yaml'}"]),
            ("nav2_planner", "planner_server", []),
            ("nav2_controller", "controller_server", ["-r", "cmd_vel:=" + NAV_CMD])):
        stack.enter_context(managed(executable, ["ros2", "run", package, executable, "--ros-args",
                                                "--params-file", config, *extra], out))
    if nav_lifecycle:
        stack.enter_context(managed("nav_lifecycle", ["ros2", "run", "nav2_lifecycle_manager", "lifecycle_manager",
            "--ros-args", "-p", "autostart:=true", "-p", "use_sim_time:=true", "-p", "bond_timeout:=40.0",
            "-p", "node_names:=[map_server,planner_server,controller_server]"], out))
    return env


def open_viewer(stack, output, env, preview_sec):
    viewer_env = dict(env, QT_QPA_PLATFORM="xcb", QT_X11_NO_MITSHM="1")
    # The OpenCV wheel injects its own Qt paths, which gzclient cannot load.
    for key in ("QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH", "QT_QPA_FONTDIR"):
        if "/cv2/qt/" in viewer_env.get(key, ""):
            del viewer_env[key]
    viewer = stack.enter_context(managed("gazebo_gui", ["gzclient", "--verbose"], output, viewer_env))
    wmctrl = shutil.which("wmctrl")
    if wmctrl:
        deadline = time.monotonic()+25.
        while time.monotonic() < deadline and viewer.poll() is None:
            windows = subprocess.run([wmctrl, "-lp"], capture_output=True, text=True, timeout=3.)
            for line in windows.stdout.splitlines():
                fields = line.split(maxsplit=4)
                if len(fields) == 5 and fields[2] == str(viewer.pid) and "gazebo" in fields[4].lower():
                    subprocess.run([wmctrl, "-ia", fields[0]], check=False, timeout=3.)
                    break
            else:
                time.sleep(.25)
                continue
            break
        else:
            raise RuntimeError(f"Gazebo viewer did not open (exit={viewer.poll()}); see gazebo_gui.log")
    deadline = time.monotonic()+preview_sec
    while time.monotonic() < deadline and viewer.poll() is None:
        time.sleep(.2)
    if viewer.poll() is not None:
        raise RuntimeError(f"Gazebo viewer closed (exit={viewer.returncode}); see gazebo_gui.log")
    return viewer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--model", type=Path, help="PPO comparison baseline")
    model.add_argument("--vla-adapter", type=Path, help="Lite6 SmolVLA action-expert weights")
    model.add_argument("--record-grid", action="store_true", help="Capture labeled wrist demos in the full scene")
    model.add_argument("--vla-task-adapter", type=Path, help="Full-task Lite6 SmolVLA weights")
    model.add_argument("--record-vla-task", action="store_true", help="Record an entire MoveIt demonstration")
    parser.add_argument("--task-side", choices=("left", "right"), default="left")
    parser.add_argument("--task-pair", type=int, nargs=2, metavar=("FRUIT1", "FRUIT2"),
                        help="Use a different pair of existing fruit in a parked training scene")
    parser.add_argument("--promote-background", type=int, nargs=2, metavar=("SITE1", "SITE2"),
                        help="Use two existing background sites as physics-enabled training fruit")
    paper = parser.add_mutually_exclusive_group()
    paper.add_argument("--paper-pair", nargs=2, metavar=("TARGET", "CONTEXT"),
                        help="Record by original orchard site ID, with a fixed camera and unmodified stems")
    paper.add_argument("--paper-target", metavar="TARGET", help="A single annotated fruit for capture or research policy tests")
    parser.add_argument("--paper-direction", type=float, nargs=2, metavar=("AZIMUTH", "ELEVATION"),
                        help="Test a designated research approach direction with the usual collision checks")
    parser.add_argument("--paper-chain-weights", type=Path, help="Rank directions from the live wrist camera before closing")
    parser.add_argument("--paper-chain-order", choices=("learned", "fixed"), default="learned")
    parser.add_argument("--paper-chain-budget", type=int, default=6)
    parser.add_argument("--paper-overview-first", action="store_true", help="Try the calibrated chassis RGB-D view before wrist scouting")
    parser.add_argument("--paper-ik-priority", action="store_true", help="Screen directions with short IK before the normal full-chain budget")
    parser.add_argument("--task-camera-origin", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="Mountpoint in base_link for a custom training pair")
    parser.add_argument("--training-wood-cache", type=Path, help="Full orchard collision mesh for custom training stations")
    parser.add_argument("--fruit", type=int, choices=(1, 2), default=1, help="Number of successful picks required")
    parser.add_argument("--test-offset-mm", type=int, choices=(0, 4, 8, -4, -8), default=8)
    parser.add_argument("--arm-only", action="store_true", help="Parked checkout, not a whole-route test")
    parser.add_argument("--park-fruit", type=int, choices=(5, 7), default=7)
    parser.add_argument("--park-pose", type=float, nargs=3, metavar=("X", "Y", "YAW"),
                        help="Reproduce an observed parking pose in arm-only checkout")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--gui-preview-sec", type=int, default=0, help="Viewer time before the task begins")
    parser.add_argument("--gui-hold-sec", type=int, default=0, help="Viewer time after the task ends")
    parser.add_argument("--record-video", action="store_true", help="Record a parked harvest as MP4")
    args = parser.parse_args()
    if args.park_pose is not None and not args.arm_only:
        parser.error("--park-pose requires --arm-only")
    if args.record_grid and not args.arm_only:
        parser.error("--record-grid requires --arm-only")
    if args.record_vla_task and not args.arm_only:
        parser.error("--record-vla-task requires --arm-only")
    if args.record_video and not args.arm_only:
        parser.error("--record-video currently requires --arm-only")
    if (min(args.gui_preview_sec, args.gui_hold_sec) < 0 or
            ((args.gui_preview_sec or args.gui_hold_sec) and not args.gui)):
        parser.error("Nonnegative GUI viewing times require --gui")
    whole_task = args.record_vla_task or args.vla_task_adapter is not None
    paper_sites = args.paper_pair or ([args.paper_target] if args.paper_target else None)
    if whole_task and args.fruit != 1:
        parser.error("Whole-task VLA currently supports one specified apple per episode")
    if (args.task_pair or args.promote_background) and not (whole_task and args.arm_only and args.park_pose):
        parser.error("A custom training pair requires whole-task mode, --arm-only and --park-pose")
    if paper_sites and (not (whole_task and args.arm_only and args.park_pose and args.training_wood_cache)
            or args.task_pair or args.promote_background or args.task_camera_origin):
        parser.error("Research collection requires whole-task mode, --arm-only, --park-pose and --training-wood-cache"
                     " and replaces the other pair and camera arguments")
    if args.task_camera_origin is not None:
        x, y, z = args.task_camera_origin
        if not ((args.task_pair or args.promote_background) and -.3 <= x <= .5 and
                -.35 <= y <= .35 and .40 <= z <= .95):
            parser.error("Custom camera origin needs a training pair and must remain over the chassis")
    if args.training_wood_cache is not None and not (args.task_pair or args.promote_background or paper_sites):
        parser.error("--training-wood-cache requires a custom parked training pair")
    if args.park_pose is not None and not all(math.isfinite(x) for x in args.park_pose):
        parser.error("--park-pose must have finite coordinates")
    if args.paper_direction is not None and (not args.paper_target or not all(map(math.isfinite, args.paper_direction))
            or abs(args.paper_direction[0]) > math.pi or abs(args.paper_direction[1]) > .8):
        parser.error("--paper-direction requires an isolated --paper-target and physically meaningful angles")
    paper_chain = None
    if (args.paper_overview_first or args.paper_ik_priority) and args.paper_chain_weights is None:
        parser.error("Paper vision and IK ordering options require --paper-chain-weights")
    if args.paper_chain_weights is not None:
        if (not args.paper_target or args.paper_direction is not None or args.test_offset_mm != 0 or
                not 1 <= args.paper_chain_budget <= 14 or not args.paper_chain_weights.is_file()):
            parser.error("Paper chain models require an annotated --paper-target, zero injected offset, valid weights and budget")
        paper_chain = dict(weights=str(args.paper_chain_weights.resolve()), order=args.paper_chain_order,
                           budget=args.paper_chain_budget, ik_sec=.32, plan_sec=.75)
        if args.paper_overview_first:
            paper_chain["overview_first"] = True
        if args.paper_ik_priority:
            paper_chain["ik_priority"] = True
    domain = "96" if paper_sites else "94"
    if os.environ.get("ROS_LOCALHOST_ONLY") != "1" or os.environ.get("ROS_DOMAIN_ID") != domain:
        raise RuntimeError(f"Use the domain-{domain} loopback-only launcher")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    scene = out / "scene"
    prepare(args.source.resolve(), scene, args.arm_only, args.park_pose, whole_task,
            args.task_pair, args.promote_background, args.task_camera_origin, args.training_wood_cache,
            args.record_video, args.gui, paper_sites, args.paper_direction, paper_chain)
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    rclpy.init(args=["--ros-args", "-r", "/fastlivo_rtk/ready:=/apple_rl/base/ready",
                     "-r", "/fastlivo_rtk/odometry:=/apple_rl/base/map_pose"])
    try:
        with ExitStack() as stack:
            adapter = args.vla_task_adapter or args.vla_adapter
            if adapter is not None:
                policy = stack.enter_context(connect_vla(adapter.resolve(), out / "smolvla.log", whole_task=whole_task))
                if whole_task and policy.metadata["view_schema"] not in TASK_SCHEMAS:
                    raise RuntimeError("The policy is not a whole-task Lite6 adapter")
                if args.paper_target and policy.metadata.get("supports_annotated_target") is not True:
                    raise RuntimeError("This adapter was not trained for annotated fruit")
            elif args.record_grid or args.record_vla_task:
                policy = None
            else:
                import torch
                from stable_baselines3 import PPO

                torch.set_num_threads(2)
                policy = PPO.load(args.model, device="cpu")
                if policy.observation_space.shape != (3,):
                    raise ValueError("Baseline requires the depth-feature PPO model")
            gui_env = start_stack(stack, scene, out, args.arm_only)
            bridge = stack.enter_context(navigation_bridge())
            if args.record_video:
                stack.enter_context(record_video(out))
            mission = LocalMission(scene / "rdk", out, bridge, policy, args.test_offset_mm * .001,
                                   args.task_side if whole_task else None)
            if adapter is not None:
                mission.report["vla"] = policy.metadata
            viewer = None

            def preview():
                nonlocal viewer
                viewer = open_viewer(stack, out, gui_env, args.gui_preview_sec)

            try:
                if args.arm_only:
                    mission.arm_test(args.park_fruit, preview if args.gui else None)
                else:
                    if args.gui:
                        preview()
                    mission.run(True, args.fruit, args.fruit)
            except Exception as error:
                mission.report.update(status="failed", error=str(error))
                mission.harvester.report.update(status="failed", error=str(error))
                mission.harvester.event("failed", error=str(error))
                raise
            finally:
                mission.close()
            print(json.dumps(dict(status=mission.report["status"], harvested=mission.report.get("harvested"),
                                  finish_error_m=mission.report.get("observed_finish_position_error_m"))), flush=True)
            deadline = time.monotonic()+max(1.5 if args.record_video else 0., args.gui_hold_sec)
            while time.monotonic() < deadline and (viewer is None or viewer.poll() is None):
                time.sleep(.2)
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
