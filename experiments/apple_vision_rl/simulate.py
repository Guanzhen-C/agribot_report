"""Capture and run a finite-action visual alignment policy in local Gazebo."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import xml.etree.ElementTree as ET

import cv2
from gazebo_msgs.msg import ContactsState, ModelStates
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from task import COMMIT, IMAGE_SIZE, MAX_ACTIONS, STAGE_ACTIONS, depth_observation


ARM_TOPIC = "/apple_rl/arm/set_joint_trajectory"
SIM_PLUGINS = {"libgazebo_ros_state.so", "libgazebo_ros_camera.so", "libgazebo_ros_bumper.so",
               "libgazebo_ros_joint_pose_trajectory.so", "libgazebo_ros_joint_state_publisher.so",
               "libagribot_simulation_sensor_visual.so"}


def verify_isolated_scene(path):
    world = ET.parse(path / "world.sdf").getroot()
    fixed = world.find("world/model[@name='hil_ackermann']/joint[@name='apple_rl_park']")
    if fixed is None or fixed.get("type") != "fixed" or fixed.findtext("parent") != "world":
        raise ValueError("Only the fixed, prepared local Car0 scene is accepted")
    for plugin in world.iter("plugin"):
        if plugin.get("filename") not in SIM_PLUGINS:
            raise ValueError(f"Unexpected plugin in local training scene: {plugin.get('filename')}")


def nsec(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def prepare_observation(rgb):
    return cv2.resize(rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA).transpose(2, 0, 1).copy()


class WristRig(Node):
    def __init__(self, manifest):
        super().__init__("local_apple_vision_rl")
        self.manifest = manifest
        self.names = manifest["joint_names"]
        self.opening = manifest["opening"]
        self.joints, self.rgb, self.depth, self.base_pose = None, None, None, None
        self.contacts = {1: [], 2: []}
        self.contact_after = 0
        self.trajectory = self.create_publisher(JointTrajectory, ARM_TOPIC, 1)
        self.create_subscription(JointState, "/apple_rl/arm/joint_states", self.on_joints, 4)
        for topic, field in (("image_raw", "rgb"), ("depth/image_raw", "depth")):
            self.create_subscription(Image, "/apple_rl/wrist/"+topic,
                                     lambda msg, name=field: setattr(self, name, msg), qos_profile_sensor_data)
        self.create_subscription(ModelStates, "/gazebo/model_states", self.on_models, qos_profile_sensor_data)
        for finger in (1, 2):
            self.create_subscription(ContactsState, f"/apple_rl/gripper/finger{finger}/contacts",
                                     lambda msg, i=finger: self.on_contact(i, msg), qos_profile_sensor_data)

    def on_joints(self, msg):
        positions = dict(zip(msg.name, msg.position))
        if all(name in positions for name in self.names):
            self.joints = nsec(msg.header.stamp), np.array([positions[name] for name in self.names])

    def on_models(self, msg):
        if "hil_ackermann" in msg.name:
            p = msg.pose[msg.name.index("hil_ackermann")].position
            self.base_pose = [p.x, p.y, p.z]

    def on_contact(self, finger, msg):
        stamp = nsec(msg.header.stamp)
        if stamp < self.contact_after:
            return
        needle = self.manifest["fruit"] + "::fruit::grasp_stem"
        for state in msg.states:
            if any(needle in name for name in (state.collision1_name, state.collision2_name)):
                self.contacts[finger].append(stamp)

    def wait(self, condition, timeout, label):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if condition():
                return
            rclpy.spin_once(self, timeout_sec=.03)
        raise TimeoutError(label)

    def ready(self):
        self.wait(lambda: self.trajectory.get_subscription_count() == 1 and self.base_pose is not None
                  and self.rgb is not None and self.joints is not None,
                  60, "Gazebo arm, state, and wrist camera did not all become ready")
        if np.linalg.norm(np.subtract(self.manifest["base"], self.base_pose)) > .005:
            raise RuntimeError("The parked chassis is not at its configured position")

    def move(self, q, fingers=None, duration=0., *, closing=False):
        fingers = self.opening if fingers is None else fingers
        target = np.r_[q, fingers, fingers]
        stamp = self.joints[0]
        steps = max(1, int(duration * 50))
        start_q = self.joints[1]
        points = np.linspace(start_q, target, steps+1)[1:]
        message = JointTrajectory(joint_names=self.names)
        message.header.frame_id = "hil_ackermann::base_link"
        for point in points:
            entry = JointTrajectoryPoint(positions=point.tolist())
            entry.time_from_start.nanosec = 20_000_000
            message.points.append(entry)
        self.trajectory.publish(message)
        checked = slice(0, 6) if closing else slice(None)
        try:
            self.wait(lambda: self.joints[0] > stamp + int(duration * 1e9)
                      and np.max(np.abs(self.joints[1][checked]-target[checked])) < .001,
                      2, "Mounted Lite6 did not reach the requested simulated pose")
        except TimeoutError as error:
            raise TimeoutError(f"{error}: joint deviations {np.round(self.joints[1]-target, 4).tolist()}") from error
        return self.joints[0]

    def frames(self, stamp):
        self.wait(lambda: self.rgb is not None and self.depth is not None
                  and nsec(self.rgb.header.stamp) > stamp and nsec(self.depth.header.stamp) > stamp
                  and abs(nsec(self.rgb.header.stamp)-nsec(self.depth.header.stamp)) <= 25_000_000,
                  10, "Fresh, synchronized RGB-D frames unavailable")
        if self.rgb.encoding not in ("rgb8", "bgr8") or self.depth.encoding != "32FC1":
            raise ValueError(f"Unexpected wrist encodings: {self.rgb.encoding}, {self.depth.encoding}")
        rgb = np.frombuffer(self.rgb.data, dtype=np.uint8).reshape(self.rgb.height, self.rgb.step)
        rgb = rgb[:, :self.rgb.width*3].reshape(self.rgb.height, self.rgb.width, 3)
        depth = np.frombuffer(self.depth.data, dtype=np.dtype(">f4" if self.depth.is_bigendian else "<f4"))
        depth = depth.reshape(self.depth.height, self.depth.step//4)[:, :self.depth.width].copy()
        return rgb.copy() if self.rgb.encoding == "rgb8" else rgb[:, :, ::-1].copy(), depth

    def attempt(self, slot):
        result = dict(finger_contacts={1: 0, 2: 0}, bilateral=False)
        try:
            for q in slot["approach"]:
                self.move(q)
            self.contacts = {1: [], 2: []}
            self.contact_after = self.joints[0]
            # Sample the original simulated close command; no fruit is moved or attached.
            self.move(slot["approach"][-1], fingers=.0013, duration=.2, closing=True)
            deadline = time.monotonic() + .6
            while not all(self.contacts.values()) and time.monotonic() < deadline:
                rclpy.spin_once(self, timeout_sec=.03)
            result["finger_contacts"] = {finger: len(stamps) for finger, stamps in self.contacts.items()}
            result["bilateral"] = any(abs(left-right) <= 100_000_000
                                      for left in self.contacts[1] for right in self.contacts[2])
        except TimeoutError as error:
            result["reason"] = str(error)
        # Back out while reopening; waiting for a fully open gripper in contact can deadlock.
        self.move(slot["joints"], fingers=self.opening, duration=.26)
        return result


@contextmanager
def gazebo(scene, log, *, factory=False):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, GAZEBO_MASTER_URI=f"http://127.0.0.1:{port}",
               GAZEBO_IP="127.0.0.1", GAZEBO_MODEL_DATABASE_URI="")
    plugins = ["-s", "libgazebo_ros_init.so"]
    if factory:
        plugins += ["-s", "libgazebo_ros_factory.so"]
    with log.open("w") as stream:
        process = subprocess.Popen(["gzserver", "--verbose", str(scene / "world.sdf"), *plugins], env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            yield process, env
        finally:
            stop_group(process)


def stop_group(process):
    for sig, timeout in ((signal.SIGINT, 5), (signal.SIGTERM, 3), (signal.SIGKILL, 3)):
        if process.poll() is not None:
            break
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=timeout)
            break
        except subprocess.TimeoutExpired:
            continue


def save_image(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Unable to write {path}")


def capture(node, slots, out, probe):
    images, depths, result = [], [], []
    for slot in slots:
        stamp = node.move(slot["joints"], duration=.12)
        rgb, depth = node.frames(stamp)
        name = f"wrist_{slot['offset_mm']:+03d}"
        save_image(out / f"{name}.png", rgb)
        images.append(prepare_observation(rgb))
        depths.append(depth.astype(np.float16))
        trial = node.attempt(slot) if probe else dict(finger_contacts={}, bilateral=False)
        record = dict(offset_mm=slot["offset_mm"], valid_depth_pixels=int(np.isfinite(depth).sum()), **trial)
        result.append(record)
        print(json.dumps(record), flush=True)
    np.savez_compressed(out / "wrist.npz", images=np.stack(images), depth_m=np.stack(depths),
                       offsets=np.array([item["offset_mm"] for item in result]),
                       bilateral=np.array([item["bilateral"] for item in result]))
    return result


def live_rollout(node, slots, out, model_path, start):
    from stable_baselines3 import PPO
    import torch

    torch.set_num_threads(2)
    model = PPO.load(model_path, device="cpu")
    uses_depth = model.observation_space.shape == (3,)
    trace = []
    index = next(i for i, slot in enumerate(slots) if slot["offset_mm"] == start)
    trial = dict(finger_contacts={1: 0, 2: 0}, bilateral=False)
    for step in range(MAX_ACTIONS):
        stamp = node.move(slots[index]["joints"], duration=.12)
        rgb, depth = node.frames(stamp)
        save_image(out / f"step_{step:02d}.png", rgb)
        try:
            observation = depth_observation(depth) if uses_depth else prepare_observation(rgb)
        except ValueError as error:
            trial["reason"] = str(error)
            break
        action = int(model.predict(observation, deterministic=True)[0])
        trace.append(dict(step=step, offset_mm=slots[index]["offset_mm"], action=action,
                          depth_observation=observation.tolist() if uses_depth else None))
        if action == COMMIT:
            trial = node.attempt(slots[index])
            break
        index = int(np.clip(index + STAGE_ACTIONS[action], 0, len(slots)-1))
    return dict(trace=trace, detached=False, **trial)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--start-mm", type=int, default=8)
    parser.add_argument("--only-mm", type=int)
    args = parser.parse_args()
    if os.environ.get("ROS_LOCALHOST_ONLY") != "1" or os.environ.get("ROS_DOMAIN_ID") != "92":
        raise RuntimeError("Use run_local.sh to isolate this simulation from the HIL and vehicle networks")
    verify_isolated_scene(args.scene)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.scene / "poses.json").read_text())
    rclpy.init()
    node = WristRig(manifest)
    try:
        with gazebo(args.scene, args.output / "gazebo.log") as (process, _):
            node.ready()
            slots = [slot for slot in manifest["slots"] if args.only_mm in (None, slot["offset_mm"])]
            if not slots:
                raise ValueError("No alignment slot at the requested offset")
            result = (live_rollout(node, slots, args.output, args.model, args.start_mm)
                      if args.model else capture(node, slots, args.output, args.probe))
            if process.poll() is not None:
                raise RuntimeError("Gazebo exited during the experiment")
            report = dict(result=result, vehicle="Car0", arm="Lite6", fruit=manifest["fruit"],
                          parked_base=node.base_pose, physical_can=False,
                          scope="Local RGB-D alignment and simulated stem contact; no fruit detachment")
            (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
