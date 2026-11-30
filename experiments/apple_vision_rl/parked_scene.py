"""Prepare an isolated, parked Car0/Lite6 visual alignment experiment."""

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


JOINTS = [f"manipulator_joint{i}" for i in range(1, 7)]
FINGERS = [f"manipulator_finger_joint{i}" for i in (1, 2)]
STOW = np.array([0., 0., 1.57, 0., 0., 0.])
OPENING = .0089
BASE_Z = .043  # Nominal deck height at the orchard pickup pose; the study fixes the chassis.
TCP = np.array([0., 0., .071])  # Matches the generated HIL MoveIt model.
CAMERA = np.array([-.052, 0., .012])
WRIST_FOV = 1.1
VIEW_DISTANCE = .075
OFFSETS_MM = np.arange(-12, 13, 2, dtype=int)


def words(values):
    return " ".join(str(float(value)) for value in values)


class MountedArm:
    def __init__(self, urdf):
        joints = {joint.get("name"): joint for joint in urdf.findall("joint")}
        tcp_joint = joints.get("manipulator_tcp_mount")
        self.tcp = TCP.copy()
        if tcp_joint is not None:
            origin = tcp_joint.find("origin")
            self.tcp = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            if (tcp_joint.get("type") != "fixed"
                    or tcp_joint.find("parent").get("link") != "manipulator_gripper_shell"
                    or self.tcp.shape != (3,) or not np.isfinite(self.tcp).all()
                    or rpy.shape != (3,) or not np.allclose(rpy, 0.)):
                raise ValueError("Expected a translated TCP fixed to the gripper shell")
        names = ["manipulator_mount_joint", *JOINTS, "manipulator_gripper_mount"]
        self.parts = []
        for name in names:
            joint = joints[name]
            origin = joint.find("origin")
            self.parts.append((np.fromstring(origin.get("xyz"), sep=" "),
                               Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" ")),
                               np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                               if name in JOINTS else None))
        self.lower, self.upper = [np.array([float(joints[name].find("limit").get(bound)) for name in JOINTS])
                                  for bound in ("lower", "upper")]

    def pose(self, q, point=None):
        if point is None:
            point = self.tcp
        pos, rot = np.zeros(3), Rotation.identity()
        angles = iter(q)
        for xyz, rpy, axis in self.parts:
            pos += rot.apply(xyz)
            rot *= rpy
            if axis is not None:
                rot *= Rotation.from_rotvec(axis * next(angles))
        return pos + rot.apply(point), rot

    def solve(self, point, rotation, seed, *, try_alternatives=False):
        def residual(q):
            pos, rot = self.pose(q)
            return np.r_[pos - point, .15 * (rotation.inv() * rot).as_rotvec()]

        seeds = [seed]
        if try_alternatives:
            seeds.extend(np.random.default_rng(13).uniform(self.lower, self.upper, (12, 6)))
        for start in seeds:
            answer = least_squares(residual, start, bounds=(self.lower, self.upper), max_nfev=200)
            if np.linalg.norm(answer.fun) < 1e-5:
                return answer.x
        raise RuntimeError(f"No bounded IK solution for {point.tolist()}")


def wrist_orientation_in_shell():
    forward = np.array([.025, 0., .155]) - CAMERA
    forward /= np.linalg.norm(forward)
    left = np.cross([-1., 0., 0.], forward)
    left /= np.linalg.norm(left)
    return Rotation.from_matrix(np.column_stack((forward, left, np.cross(forward, left))))


def mount_camera(link):
    sensor = ET.fromstring("""<sensor name="apple_rl_wrist" type="depth">
      <pose/><always_on>true</always_on><update_rate>40</update_rate><visualize>false</visualize>
      <camera><horizontal_fov>1.1</horizontal_fov><image><width>640</width><height>480</height>
      <format>R8G8B8</format></image><clip><near>0.02</near><far>3.0</far></clip></camera>
      <plugin name="apple_rl_wrist_camera" filename="libgazebo_ros_camera.so">
        <ros><namespace>/apple_rl</namespace></ros><camera_name>wrist</camera_name>
        <frame_name>apple_rl_wrist_optical</frame_name><min_depth>0.02</min_depth><max_depth>3.0</max_depth>
      </plugin></sensor>""")
    sensor.find("pose").text = words(np.r_[CAMERA, wrist_orientation_in_shell().as_euler("xyz")])
    sensor.find("camera/horizontal_fov").text = str(WRIST_FOV)
    link.append(sensor)


def prepare(source, out, fruit_number):
    out.mkdir(parents=True, exist_ok=False)
    mission = json.loads((source / "rdk/mission.json").read_text())
    park_x, park_y, yaw = mission["park"]
    base = np.array([park_x, park_y, BASE_Z])
    base_rotation = Rotation.from_euler("z", yaw)
    target_name = f"harvest_apple_{fruit_number}"
    target = base_rotation.inv().apply(np.array(mission["grasp_targets"][fruit_number - 1]) - base)
    arm = MountedArm(ET.parse(source / "vehicle.urdf").getroot())
    shoulder = sum((part[0] for part in arm.parts[:2]), np.zeros(3))
    horizontal = (target - shoulder) * [1, 1, 0]
    horizontal /= np.linalg.norm(horizontal)
    direction = np.cos(.2) * horizontal - np.sin(.2) * np.array([0, 0, 1])
    lateral = np.cross([0, 0, 1], horizontal)
    rotation = Rotation.from_matrix(np.column_stack((np.cross(lateral, direction), lateral, direction)))
    start = target - VIEW_DISTANCE * direction
    center_q = arm.solve(start, rotation, STOW, try_alternatives=True)
    slots = []
    for mm in OFFSETS_MM:
        shift = .001 * mm * lateral
        pre = arm.solve(start + shift, rotation, center_q)
        # Check IK along the short, straight approach, not only at its endpoint.
        approach = []
        seed = pre
        for fraction in np.linspace(0, 1, 16)[1:]:
            seed = arm.solve(start + shift + fraction * VIEW_DISTANCE * direction, rotation, seed)
            approach.append(seed.tolist())
        slots.append(dict(offset_mm=int(mm), joints=pre.tolist(), approach=approach))

    world_tree = ET.parse(source / "world.sdf")
    world = world_tree.getroot().find("world")
    target_model = world.find(f"model[@name='{target_name}']")
    if target_model is None:
        raise ValueError(f"Missing orchard model {target_name}")
    for model in list(world.findall("model")):
        if model.get("name", "").startswith("harvest_apple_") and model is not target_model:
            world.remove(model)
    for plugin in list(world.findall("plugin")):
        if plugin.get("filename") != "libgazebo_ros_state.so":
            world.remove(plugin)
    target_model.find("static").text = "true"
    world.find("physics/real_time_update_rate").text = "1000"
    # Use the same orchard geometry, but frame the parked system on launch.
    world.find("gui/camera/pose").text = words([park_x - 1.2, park_y + 1.5, 1.12, 0, .29, -.93])
    vehicle = ET.parse(source / "vehicle.sdf").getroot().find("model")
    ET.SubElement(vehicle, "pose").text = words(np.r_[base, 0., 0., yaw])
    for link in vehicle.findall("link"):
        for node in list(link):
            if node.tag == "sensor" and node.get("type") != "contact":
                link.remove(node)
        for remap in link.findall("sensor/plugin/ros/remapping"):
            remap.text = remap.text.replace("/hil/gripper/", "/apple_rl/gripper/")
    for plugin in list(vehicle.findall("plugin")):
        if plugin.get("filename") not in {"libgazebo_ros_joint_pose_trajectory.so",
                                         "libgazebo_ros_joint_state_publisher.so"}:
            vehicle.remove(plugin)
        else:
            remap = plugin.find("ros/remapping")
            left = remap.text.split(":=", 1)[0]
            remap.text = f"{left}:=/apple_rl/arm/{left}"
    # No wheel command subscriber is present in this parked simulation.
    fixed = ET.SubElement(vehicle, "joint", name="apple_rl_park", type="fixed")
    ET.SubElement(fixed, "parent").text = "world"
    ET.SubElement(fixed, "child").text = "base_link"
    mount_camera(vehicle.find("link[@name='manipulator_gripper_shell']"))
    world.append(vehicle)
    ET.indent(world_tree, space="  ")
    world_tree.write(out / "world.sdf", encoding="utf-8")
    manifest = dict(fruit=target_name, base=base.tolist(), yaw=yaw, joint_names=JOINTS+FINGERS,
                    opening=OPENING, slots=slots, target_world=mission["grasp_targets"][fruit_number-1],
                    scope="Parked full Car0 and mounted Lite6: vision alignment and stem contact only")
    (out / "poses.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fruit", default=7, type=int, choices=(5, 7))
    args = parser.parse_args()
    prepare(args.source, args.output, args.fruit)


if __name__ == "__main__":
    main()
