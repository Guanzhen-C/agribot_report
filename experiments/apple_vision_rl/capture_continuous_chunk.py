"""Passively record one research orchard run at 10 Hz in simulator time."""

import argparse
from collections import deque
import json
import os
from pathlib import Path
import shutil
import time
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image as PILImage
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Bool
from trajectory_msgs.msg import JointTrajectory

from .continuous_chunk import MAX_CMD_AGE_NS, MAX_JOINT_AGE_NS, PERIOD_NS, SCHEMA, camera_pair, causal_sample, pose_array
from .parked_scene import FINGERS, JOINTS, MountedArm


NAMES = JOINTS + FINGERS
WRIST = "/apple_rl/wrist/image_raw"
OVERVIEW = "/apple_rl/overview/image_raw"
JOINT_FEEDBACK = "/joint_states"
SERVO_OUTPUT = "/manipulator/joint_trajectory"
TRANSIT_STATUS = "/hil/gripper/transit_hold/status"
GUARD_LAG_NS = 150_000_000


def stamp_ns(message):
    stamp = message.header.stamp
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def vectors(names, values):
    if len(names) != len(values) or len(set(names)) != len(names):
        return None
    ordered = dict(zip(names, values))
    if not all(name in ordered for name in NAMES):
        return None
    result = [ordered[name] for name in NAMES]
    return result if np.isfinite(result).all() else None


def save_rgb(message, path):
    height, width = message.height, message.width
    if message.encoding not in ("rgb8", "bgr8") or not height or not width or message.step < width * 3:
        raise ValueError("Expected a valid RGB8 or BGR8 camera image")
    pixels = np.frombuffer(message.data, dtype=np.uint8).reshape(height, message.step)
    image = pixels[:, :width * 3].reshape(height, width, 3)
    PILImage.fromarray(image if message.encoding == "rgb8" else image[:, :, ::-1]).save(path, quality=92)


def tcp(arm, joints):
    p, r = arm.pose(joints[:6])
    return pose_array([*p, *r.as_quat(), joints[6] + joints[7]]).tolist()


class Recorder(Node):
    def __init__(self, source, out, *, overview_topic=OVERVIEW):
        super().__init__("apple_research_continuous_observer", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.source, self.out = source, out
        self.wrist, self.overview = deque(maxlen=24), deque(maxlen=24)
        self.joints, self.commands = deque(maxlen=500), deque(maxlen=120)
        self.hold = None
        self.latest_cmd = 0
        self.last_tick = 0
        self.arm = self.active = self.stream = None
        self.samples = self.dropped = self.camera_samples = 0
        self.create_subscription(Image, WRIST, lambda m: self.save_stamped(self.wrist, m, m), qos_profile_sensor_data)
        self.create_subscription(Image, overview_topic, lambda m: self.save_stamped(self.overview, m, m), qos_profile_sensor_data)
        self.create_subscription(JointState, JOINT_FEEDBACK, self.feedback, qos_profile_sensor_data)
        self.create_subscription(JointTrajectory, SERVO_OUTPUT, self.command, qos_profile_sensor_data)
        self.create_subscription(Bool, TRANSIT_STATUS, self.transit,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_timer(.05, self.tick)

    @staticmethod
    def save_stamped(cache, message, value):
        stamp = stamp_ns(message)
        if value is not None and stamp > 0:
            cache.append((stamp, value))

    def feedback(self, message):
        self.save_stamped(self.joints, message, vectors(message.name, message.position))

    def command(self, message):
        if len(message.points) != 1:
            return
        self.save_stamped(self.commands, message, vectors(message.joint_names, message.points[0].positions))
        if self.commands:
            self.latest_cmd = max(self.latest_cmd, self.commands[-1][0])

    def transit(self, message):
        self.hold = message.data
        if self.hold:
            self.finish(True)

    def episode(self):
        if not self.arm:
            urdf = self.source / "scene/vehicle.urdf"
            if not urdf.is_file():
                return None
            self.arm = MountedArm(ET.parse(urdf).getroot())
        folder = self.source / "episodes"
        if not folder.is_dir():
            return None
        pending = [p for p in folder.iterdir() if p.is_dir() and p.name.startswith("background_")
                   and not (p / "accepted.json").exists() and not (self.out / p.name).exists()]
        return max(pending, key=lambda p: p.stat().st_mtime_ns, default=None)

    def open_episode(self, episode, stop_tick):
        if shutil.disk_usage(self.out).free < 5 * 1024**3:
            raise RuntimeError("Not enough disk space for research images")
        self.active = self.out / episode.name
        self.active.mkdir()
        self.stream = (self.active / "samples.jsonl").open("x", buffering=1)
        self.last_tick = max(stop_tick, 0)
        self.samples = self.dropped = self.camera_samples = 0
        self.get_logger().info(f"Recording {episode.name} at {stop_tick / 1e9:.3f} s in simulator time")

    def finish(self, observed_hold):
        if self.stream is None:
            return
        self.stream.close()
        status = dict(schema=SCHEMA, source=str(self.source), site=self.active.name,
                      period_ns=PERIOD_NS, samples=self.samples, dropped=self.dropped, camera_samples=self.camera_samples,
                      terminal_hold_observed=observed_hold)
        (self.active / "recording.json").write_text(json.dumps(status, indent=2) + "\n")
        self.get_logger().info(f"Closed {self.active.name}: {self.samples} control ticks ({self.camera_samples} with RGB),"
                               f" {self.dropped} missing control ticks")
        self.active = self.stream = None

    def tick(self):
        if self.hold is not False or self.latest_cmd == 0:
            return
        end = ((self.latest_cmd - GUARD_LAG_NS) // PERIOD_NS) * PERIOD_NS
        if self.stream is None:
            episode = self.episode()
            if episode is None:
                return
            self.open_episode(episode, end)
        for tick in range(self.last_tick + PERIOD_NS, end + 1, PERIOD_NS):
            self.last_tick = tick
            feedback = causal_sample(self.joints, tick, MAX_JOINT_AGE_NS)
            sent = causal_sample(self.commands, tick, MAX_CMD_AGE_NS)
            if feedback is None or sent is None:
                self.dropped += 1
                continue
            q_ns, q = feedback
            c_ns, command = sent
            try:
                measured, target = tcp(self.arm, q), tcp(self.arm, command)
            except ValueError:
                self.dropped += 1
                continue
            row = dict(t_ns=tick, feedback_ns=q_ns, command_ns=c_ns, measured=measured, target=target,
                       measured_joints=q, command_joints=command)
            pair = camera_pair(tick, self.wrist, self.overview)
            if pair is not None:
                (w_ns, w), (o_ns, o) = pair
                w_file, o_file = f"{tick}_wrist.jpg", f"{tick}_overview.jpg"
                save_rgb(w, self.active / w_file)
                save_rgb(o, self.active / o_file)
                row.update(wrist=w_file, overview=o_file, wrist_ns=w_ns, overview_ns=o_ns)
                self.camera_samples += 1
            self.stream.write(json.dumps(row, allow_nan=False) + "\n")
            self.samples += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-root", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--output", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--timeout-wall-seconds", type=float, default=3600.)
    args = parser.parse_args()
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("94", "1"):
        raise SystemExit("The passive recorder must run in the private software-only ROS domain 94")
    if args.timeout_wall_seconds <= 0. or args.output == args.capture_root or args.capture_root in args.output.parents:
        parser.error("Use an independent output directory and a positive recording deadline")
    args.output.mkdir(parents=True, exist_ok=False)
    rclpy.init(args=[])
    node = Recorder(args.capture_root, args.output)
    deadline = time.monotonic() + args.timeout_wall_seconds
    next_check = time.monotonic()
    try:
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.1)
            if time.monotonic() > next_check:
                next_check = time.monotonic() + 1.
                if (args.capture_root / "verified_collection.json").is_file():
                    break
                mission = args.capture_root / "mission.json"
                if mission.is_file():
                    try:
                        if json.loads(mission.read_text()).get("status") == "failed":
                            break
                    except json.JSONDecodeError:
                        pass
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.finish(False)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
