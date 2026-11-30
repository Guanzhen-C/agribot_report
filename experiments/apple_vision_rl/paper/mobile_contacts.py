"""Capture Gazebo chassis contact pairs without adding collision geometry."""

from contextlib import contextmanager
import json
import threading
import xml.etree.ElementTree as ET

from gazebo_msgs.msg import ContactsState
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


def mount_contacts(vehicle):
    topics = []
    for link in vehicle.findall("link"):
        name = link.get("name")
        if name != "base_link" and not name.endswith("_wheel_link"):
            continue
        collisions = link.findall("collision")
        if not collisions:
            raise ValueError(f"Contact instrument has no collision to track: {name}")
        topic = f"/apple_rl/mobile_contact/{name}"
        sensor = ET.SubElement(link, "sensor", name=f"research_contact_{name}", type="contact")
        ET.SubElement(sensor, "always_on").text = "true"
        ET.SubElement(sensor, "update_rate").text = "20"
        contact = ET.SubElement(sensor, "contact")
        for collision in collisions:
            ET.SubElement(contact, "collision").text = collision.get("name")
        plugin = ET.SubElement(sensor, "plugin", name=f"research_bumper_{name}", filename="libgazebo_ros_bumper.so")
        ET.SubElement(ET.SubElement(plugin, "ros"), "remapping").text = f"bumper_states:={topic}"
        topics.append(topic)
    return topics


@contextmanager
def record_contacts(path, topics):
    with path.open("x", buffering=1) as stream:
        node = Node("research_mobile_contacts")

        def record(topic, message):
            stamp = message.header.stamp
            stream.write(json.dumps(dict(topic=topic, sim_ns=stamp.sec*1_000_000_000+stamp.nanosec,
                 pairs=[[item.collision1_name, item.collision2_name] for item in message.states]))+"\n")

        for topic in topics:
            node.create_subscription(ContactsState, topic, lambda message, t=topic: record(t, message), qos_profile_sensor_data)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        thread = threading.Thread(target=executor.spin, daemon=True)
        thread.start()
        try:
            yield
        finally:
            executor.shutdown()
            thread.join(timeout=3.)
            node.destroy_node()
