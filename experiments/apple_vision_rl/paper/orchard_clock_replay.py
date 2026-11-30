"""Run the isolated orchard collector with a measured native Gazebo clock rate."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import time
from unittest.mock import patch

from . import full_orchard_collect as collect, full_orchard_retimed_campaign as campaign
from . import full_orchard_settled_replay as settled
from .approach_capture import fingerprints


CLOCK_HZ = 100.
MAX_MEDIAN_NS = 12_000_000
CLOCK_DEADLINE_S = 14.
CLOCK_SAMPLE_COUNT = 49
RESEARCH_DOMAINS = {"90", "94", "96"}


def check_scope():
    if (os.environ.get("ROS_DOMAIN_ID") not in RESEARCH_DOMAINS or os.environ.get("ROS_LOCALHOST_ONLY") != "1"
            or os.environ.get("ROS_DISCOVERY_SERVER")):
        raise RuntimeError("Fast clock tests are limited to the isolated software-only orchard")


def clock_summary(stamps):
    if len(stamps) < CLOCK_SAMPLE_COUNT:
        raise ValueError("The real Gazebo clock did not publish enough fresh samples")
    intervals = [b-a for a, b in zip(stamps, stamps[1:])]
    median = statistics.median(intervals)
    if min(intervals) <= 0 or not 8_000_000 <= median <= MAX_MEDIAN_NS or max(intervals) > 35_000_000:
        raise ValueError(f"Actual published clock intervals do not meet 100 Hz: median {median} ns")
    return dict(stamps_ns=stamps, actual_median_ns=median, actual_max_ns=max(intervals), required_hz=CLOCK_HZ)


def measure(process):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rosgraph_msgs.msg import Clock

    node = Node("apple_research_clock_check")
    stamps = []

    def record(msg):
        value = msg.clock.sec*1_000_000_000 + msg.clock.nanosec
        if value > 0:
            stamps.append(value)

    node.create_subscription(Clock, "/clock", record, qos_profile_sensor_data)
    deadline = time.monotonic()+CLOCK_DEADLINE_S
    try:
        while len(stamps) < CLOCK_SAMPLE_COUNT and time.monotonic() < deadline:
            if process.poll() is not None or node.count_publishers("/clock") > 1:
                raise RuntimeError("Expected exactly one private native Gazebo clock provider")
            rclpy.spin_once(node, timeout_sec=.10)
        names = node.get_publishers_info_by_topic("/clock")
        if len(names) != 1 or names[0].node_name != "gazebo":
            raise RuntimeError("The clock witness was not published by the local Gazebo plugin")
        return clock_summary(stamps)
    finally:
        node.destroy_node()


@contextmanager
def fast_gazebo(scene, log, *, factory=False):
    from ..simulate import stop_group

    check_scope()
    params = log.with_name("native_gazebo_clock.yaml")
    with params.open("x") as stream:
        stream.write(f"gazebo:\n  ros__parameters:\n    publish_rate: {CLOCK_HZ:.1f}\n")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, GAZEBO_MASTER_URI=f"http://127.0.0.1:{port}",
               GAZEBO_IP="127.0.0.1", GAZEBO_MODEL_DATABASE_URI="")
    plugins = ["-s", "libgazebo_ros_init.so"]
    if factory:
        plugins += ["-s", "libgazebo_ros_factory.so"]
    with log.open("x") as stream:
        process = subprocess.Popen(["gzserver", "--verbose", str(scene/"world.sdf"), *plugins,
            "--ros-args", "--params-file", str(params.resolve()), "--"], env=env, stdout=stream,
            stderr=subprocess.STDOUT, start_new_session=True)
        try:
            report = measure(process)
            report["inputs"] = fingerprints([params, Path(__file__)])
            collect.save(log.with_name("native_gazebo_clock.json"), report)
            print(json.dumps({k: report[k] for k in ("actual_median_ns", "actual_max_ns")}), flush=True)
            yield process, env
        finally:
            stop_group(process)


def run():
    import full_local as engine

    reenter, archive = campaign.isolated_command, collect.save

    def launch(module, domain, options):
        if (module, domain) != ("full_orchard_settled_replay", 94):
            raise ValueError("Do not replace unrelated simulator sessions")
        return reenter("orchard_clock_replay", domain, options)

    def save(path, data):
        if path.name == "capture_protocol.json":
            data = data | dict(inputs=data["inputs"] | fingerprints([Path(__file__)]), native_clock_hz=CLOCK_HZ)
        if path.name == "verified_collection.json":
            checked = path.with_name("native_gazebo_clock.json")
            data = data | dict(inputs=data["inputs"] | fingerprints([checked]))
        return archive(path, data)

    with (patch.object(campaign, "isolated_command", launch), patch.object(engine, "gazebo", fast_gazebo),
          patch.object(collect, "save", save)):
        settled.main()


def probe(output):
    import rclpy

    check_scope()
    if os.environ["ROS_DOMAIN_ID"] != "90":
        raise RuntimeError("The empty-world clock probe has its own ROS domain")
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile("/usr/share/gazebo-11/worlds/empty.world", output/"world.sdf")
    rclpy.init(args=[])
    try:
        with fast_gazebo(output, output/"gazebo.log"):
            pass
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    import sys

    if "--clock-probe" in sys.argv:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--clock-probe", type=lambda p: Path(p).resolve(), required=True)
        probe(parser.parse_args().clock_probe)
    else:
        run()
