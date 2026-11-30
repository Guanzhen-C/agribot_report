"""Send only requested RGB-D frames and native stem events across the HIL link."""

import argparse
from collections import deque
import json
from pathlib import Path
import sys

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.utilities import remove_ros_args
from sensor_msgs.msg import Image
from std_msgs.msg import Int64MultiArray, String

from .orchard_optics import CAMERAS
from .orbot import latest_pair, stamp_ns


class Relay(Node):
    def __init__(self, trace, send_images):
        super().__init__("hil_orbot_relay")
        self.trace = trace
        self.reader = None
        self.events = self.create_publisher(String, "/hil/orbot/stem_event", 100)
        self.pending = None
        self.inputs = []
        self.outputs = []
        if send_images:
            self.create_subscription(Int64MultiArray, "/hil/orbot/camera_request", self.request, 4)
            for name in CAMERAS:
                queues = []
                outputs = []
                for suffix in ("image_raw", "depth/image_raw"):
                    queue = deque(maxlen=12)
                    queues.append(queue)
                    self.create_subscription(Image, f"/apple_rl/{name}/{suffix}",
                        lambda msg, q=queue: q.append((stamp_ns(msg), msg)), qos_profile_sensor_data)
                    outputs.append(self.create_publisher(Image, f"/hil/orbot/{name}/{suffix}", qos_profile_sensor_data))
                self.inputs.append(queues)
                self.outputs.append(outputs)
        self.create_timer(.02, self.update)

    def request(self, request):
        if len(request.data) == 2 and 0 <= request.data[0] < len(self.inputs) and request.data[1] > 0:
            self.pending = tuple(request.data)

    def update(self):
        if self.reader is None and self.trace.is_file():
            self.reader = self.trace.open()
        if self.reader is not None:
            for _ in range(100):
                pos = self.reader.tell()
                line = self.reader.readline()
                if not line.endswith("\n"):
                    self.reader.seek(pos)
                    break
                if json.loads(line)["event"] in {"established_grip", "break", "opened_grip", "grip_slipped"}:
                    self.events.publish(String(data=line))
        if self.pending is not None:
            index, after = self.pending
            pair = latest_pair(*self.inputs[index], after, 25_000_000 if index == 2 else 0)
            if pair is not None:
                for publisher, frame in zip(self.outputs[index], pair[:2], strict=True):
                    publisher.publish(frame)
                self.pending = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--send-images", action="store_true")
    args = parser.parse_args(remove_ros_args(args=sys.argv)[1:])
    rclpy.init()
    node = Relay(args.trace, args.send_images)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node.reader is not None:
            node.reader.close()
        node.destroy_node()
        rclpy.try_shutdown()
