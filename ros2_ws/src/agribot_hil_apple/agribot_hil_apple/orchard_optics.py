"""Camera calibration shared by the Gazebo vehicle and RGB-D controller."""

import math
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


OVERVIEW_FOV, WRIST_FOV = math.radians(100), math.radians(79)
OVERVIEW = ((.06, .18, .88, 0., .52, -.28), (.06, -.18, .88, 0., .52, -.95))
TCP = np.array([0., 0., .071])
WRIST_MOUNT = np.array([-.064, 0., .031])
_forward = np.array([.004, 0., .145]) - WRIST_MOUNT
_forward /= np.linalg.norm(_forward)
_left = np.cross([-1., 0., 0.], _forward)
_left /= np.linalg.norm(_left)
WRIST_ROT = Rotation.from_matrix(np.column_stack((_forward, _left, np.cross(_forward, _left))))
CAMERAS = ("orbot_overview_0", "orbot_overview_1", "wrist")


def mount_cameras(vehicle, overview=OVERVIEW):
    for i, name in enumerate(CAMERAS):
        wrist = i == 2
        mount = np.r_[WRIST_MOUNT, WRIST_ROT.as_euler("xyz")] if wrist else overview[i]
        near, far = (.02, 3.) if wrist else (.04, 15.)
        hz = 40 if wrist else 12
        fov = WRIST_FOV if wrist else OVERVIEW_FOV
        link = "manipulator_gripper_shell" if wrist else "base_link"
        node = vehicle.find(f"link[@name='{link}']")
        if node is None or node.find(f"sensor[@name='{name}']") is not None:
            raise ValueError(f"Cannot mount RGB-D camera {name} on {link}")
        node.append(ET.fromstring(f"""
            <sensor name="{name}" type="depth">
              <pose>{' '.join(map(str, mount))}</pose>
              <always_on>true</always_on><update_rate>{hz}</update_rate><visualize>false</visualize>
              <camera><horizontal_fov>{fov}</horizontal_fov>
                <image><width>640</width><height>480</height><format>R8G8B8</format></image>
                <clip><near>{near}</near><far>{far}</far></clip>
              </camera>
              <plugin name="{name}_rgbd" filename="libgazebo_ros_camera.so">
                <ros><namespace>/apple_rl</namespace></ros><camera_name>{name}</camera_name>
                <frame_name>{name}_optical</frame_name><min_depth>{near}</min_depth><max_depth>3.0</max_depth>
              </plugin>
            </sensor>"""))
