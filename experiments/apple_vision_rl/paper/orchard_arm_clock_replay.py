"""Keep navigation on the original clock and drive only the arm servo at high rate."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import statistics
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

from . import full_orchard_collect as collect, full_orchard_retimed_campaign as campaign
from . import full_orchard_settled_replay as settled
from .approach_capture import fingerprints
from .orchard_clock_replay import check_scope


ARM_TOPIC = "/apple_rl/arm_clock"
ENV = "APPLE_RESEARCH_ARM_CLOCK_PLUGIN"
NATIVE = "/clock"
SERVO = "/manipulator/joint_trajectory"
NODE = "apple_research_arm_clock"


def clock_plugin():
    path = Path(os.environ[ENV]).resolve(strict=True)
    if path.name != "libapple_research_arm_clock.so":
        raise ValueError("Only the research-only arm clock plugin is accepted")
    return path


def stamp_ns(value):
    return value.sec*1_000_000_000 + value.nanosec


def interval_stats(stamps, lo, hi, max_gap):
    if len(stamps) < 2:
        raise ValueError("At least two fresh source stamps are needed to test cadence")
    intervals = [b-a for a,b in zip(stamps,stamps[1:])]
    median = statistics.median(intervals)
    if not 0 < min(intervals) or not lo <= median <= hi or max(intervals) > max_gap:
        raise ValueError(f"Unexpected native simulation-time cadence: {intervals}")
    return dict(stamps_ns=stamps, median_ns=median, max_ns=max(intervals))


def observe(process, *, servo=False):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from rosgraph_msgs.msg import Clock
    from trajectory_msgs.msg import JointTrajectory

    specifications = {
        SERVO: (JointTrajectory, lambda m: m.header.stamp, 28, "hil_arm_position_servo", (17, 24, 49)),
    } if servo else {
        NATIVE: (Clock, lambda m: m.clock, 18, "gazebo", (90, 110, 245)),
        ARM_TOPIC: (Clock, lambda m: m.clock, 45, NODE, (8, 12, 36)),
    }
    node = Node("apple_research_servo_clock_check" if servo else "apple_research_arm_clock_check")
    rows = {topic: [] for topic in specifications}

    def callback(topic, get_stamp, count, message):
        stamp = stamp_ns(get_stamp(message))
        if stamp > 0 and len(rows[topic]) < count:
            rows[topic].append(stamp)

    for topic, (kind, get_stamp, count, _, _) in specifications.items():
        node.create_subscription(kind, topic, lambda m, k=topic, g=get_stamp, n=count: callback(k,g,n,m),
                                 qos_profile_sensor_data)
    until = time.monotonic() + 24.
    try:
        while any(len(rows[k]) < conf[2] for k, conf in specifications.items()):
            if (time.monotonic() > until or process.poll() is not None or
                    any(node.count_publishers(topic) > 1 for topic in specifications)):
                raise RuntimeError("No uniquely witnessed native arm-clock/servo stream")
            rclpy.spin_once(node, timeout_sec=.08)
        receipts = {}
        for topic, (_, _, _, expected, limits) in specifications.items():
            pubs = node.get_publishers_info_by_topic(topic)
            if len(pubs) != 1 or pubs[0].node_name != expected:
                raise RuntimeError(f"Unexpected Gazebo publisher for {topic}")
            receipts[topic] = interval_stats(rows[topic], *(m*1_000_000 for m in limits))
        return receipts
    finally:
        node.destroy_node()


def insert_clock(scene, plugin):
    path = scene / "world.sdf"
    doc = ET.parse(path)
    world = doc.find("world")
    if world.find(f"plugin[@name='{NODE}']") is not None:
        raise ValueError("The generated world already has a secondary clock")
    ET.SubElement(world, "plugin", name=NODE, filename=str(plugin))
    doc.write(path, encoding="utf-8")


@contextmanager
def patched_arm_clock(engine):
    plugin = clock_plugin()
    original_stage, original_gazebo, original_managed, original_save = collect.stage, engine.gazebo, engine.managed, collect.save
    source = Path(__file__).parent/"sim_arm_clock"
    pins = fingerprints([Path(__file__), source/"arm_clock.cpp", source/"CMakeLists.txt", plugin])

    def stage(engine, source, scene, *args, **kwargs):
        result = original_stage(engine, source, scene, *args, **kwargs)
        insert_clock(scene, plugin)
        return result

    @contextmanager
    def gazebo(scene, log, **kwargs):
        check_scope()
        with original_gazebo(scene, log, **kwargs) as running:
            clocks = observe(running[0])
            original_save(log.with_name("isolated_arm_clock.json"), dict(streams=clocks, inputs=pins))
            print(json.dumps({k: v["median_ns"] for k,v in clocks.items()}), flush=True)
            yield running

    @contextmanager
    def managed(name, command, out, env=None):
        if name == "arm_servo":
            if list(command[1:]) != ["-m", "agribot_hil_apple.arm_servo"]:
                raise ValueError("Only the original local arm position servo may use the separate clock")
            command = [*command, "--ros-args", "-r", f"{NATIVE}:={ARM_TOPIC}"]
        with original_managed(name, command, out, env) as child:
            if name == "arm_servo":
                signal = observe(child, servo=True)
                original_save(out/"isolated_arm_servo_period.json", dict(streams=signal, inputs=pins))
                print(json.dumps({k: v["median_ns"] for k,v in signal.items()}), flush=True)
            yield child

    def save(path, data):
        if path.name == "capture_protocol.json":
            data = data | dict(inputs=data["inputs"] | pins, arm_clock_topic=ARM_TOPIC, navigation_clock=NATIVE)
        if path.name == "verified_collection.json":
            clips = [path.with_name(n) for n in ("isolated_arm_clock.json", "isolated_arm_servo_period.json")]
            data = data | dict(inputs=data["inputs"] | fingerprints(clips))
        return original_save(path, data)

    with (patch.object(collect, "stage", stage), patch.object(engine, "gazebo", gazebo),
          patch.object(engine, "managed", managed), patch.object(collect, "save", save)):
        yield gazebo, managed


def run():
    import full_local as engine

    reenter = campaign.isolated_command

    def child(module, domain, options):
        if (module, domain) != ("full_orchard_settled_replay", 94):
            raise ValueError("Only the research-only original orchard replay can be spawned")
        return reenter("orchard_arm_clock_replay", domain, options)

    with patch.object(campaign, "isolated_command", child), patched_arm_clock(engine):
        settled.main()


def probe(output):
    import full_local as engine
    import rclpy

    check_scope()
    if os.environ["ROS_DOMAIN_ID"] != "90":
        raise RuntimeError("Run clock/servo timing verification in the dedicated software domain")
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile("/usr/share/gazebo-11/worlds/empty.world", output/"world.sdf")
    insert_clock(output, clock_plugin())
    rclpy.init(args=[])
    try:
        with (patched_arm_clock(engine) as (gazebo, managed), gazebo(output, output/"gazebo.log"),
              managed("arm_servo", ["/usr/bin/python3", "-m", "agribot_hil_apple.arm_servo"], output)):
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
