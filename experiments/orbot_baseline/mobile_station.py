"""Low-speed, odometry-closed-loop final approach for the local Gazebo station test."""

import json
import math
from pathlib import Path
import time
import xml.etree.ElementTree as ET

from gazebo_msgs.msg import ContactsState
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from scipy.spatial.transform import Rotation

from agribot_hil_apple.arm_preflight import JOINTS, STOW
from agribot_hil_apple.manual_orchard_scene import OrchardBranches
from experiments.apple_vision_rl.paper.cargo_curve import LOOKAHEAD_M, TRACK_M, TRACK_RAD, braking_arc, preview_arc
from experiments.apple_vision_rl.paper.joint_stations import footprint_rectangle
from experiments.apple_vision_rl.paper.mobile_map import Grid, blocked_segment
from experiments.apple_vision_rl.paper.route_arc_control import ForwardArc
from experiments.apple_vision_rl.paper.terminal_stop import HEADING_RAD, POSITION_M, capture_egress, pose_error

from .audit_rehang_access import EXTRA_CLEARANCE_M, wood_grid


CONTACTS = ("base_link", "front_left_wheel_link", "front_right_wheel_link",
            "rear_left_wheel_link", "rear_right_wheel_link")


def contact_topic(index):
    return f"/orchard/park_contact/link_{index}"


def monitor_chassis(world):
    doc = ET.parse(world)
    car = doc.find("world/model[@name='hil_ackermann']")
    for index, name in enumerate(CONTACTS):
        link = car.find(f"link[@name='{name}']")
        collision_name = "vehicle_body_collision" if index == 0 else "wheel_collision"
        if link.find(f"collision[@name='{collision_name}']") is None:
            raise ValueError(f"Missing chassis collision in {name}")
        sensor = ET.SubElement(link, "sensor", name=f"park_contact_{index}", type="contact")
        ET.SubElement(sensor, "always_on").text = "true"
        ET.SubElement(sensor, "update_rate").text = "30"
        ET.SubElement(ET.SubElement(sensor, "contact"), "collision").text = collision_name
        plugin = ET.SubElement(sensor, "plugin", name=f"park_bumper_{index}", filename="libgazebo_ros_bumper.so")
        ET.SubElement(ET.SubElement(plugin, "ros"), "remapping").text = f"bumper_states:={contact_topic(index)}"
    doc.write(world, encoding="unicode")


class StationDriver:
    def __init__(self, arm, audit, world, *, odometry_topic="/odom", command_sink=None,
                 steer_with_clearance=False, reverse_speed_m_s=.055):
        self.arm = arm
        grid = Grid.read(Path(audit["map"]))
        self.grid = wood_grid(grid, OrchardBranches(world), audit["local_grid_center"])
        self.hull = footprint_rectangle(audit["footprint"], EXTRA_CLEARANCE_M)
        self.radius = audit["turn_radius_m"]
        self.contacts = set()
        self.odom = None
        self.command_sink = command_sink
        self.steer_with_clearance = steer_with_clearance
        self.reverse_speed_m_s = reverse_speed_m_s
        self.publisher = arm.create_publisher(Twist, "/nav2/cmd_vel", 1) if command_sink is None else None
        self.subscriptions = [arm.create_subscription(Odometry, odometry_topic, self.feedback, 10)]
        self.subscriptions.extend(arm.create_subscription(
            ContactsState, contact_topic(i), self.see_contact, 10) for i in range(len(CONTACTS)))

    def see_contact(self, message):
        for state in message.states:
            pair = (state.collision1_name, state.collision2_name)
            if any("trunks_collision" in name for name in pair):
                self.contacts.add(pair)

    def feedback(self, message):
        position, q = message.pose.pose.position, message.pose.pose.orientation
        yaw = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_euler("xyz")[2]
        stamp = message.header.stamp.sec + message.header.stamp.nanosec / 1e9
        twist = message.twist.twist
        self.odom = (stamp, (position.x, position.y), float(yaw), (twist.linear.x, twist.angular.z))

    def command(self, speed=0., yaw_rate=0.):
        if self.command_sink is not None:
            self.command_sink(speed, yaw_rate)
            return
        twist = Twist()
        twist.linear.x, twist.angular.z = speed, yaw_rate
        self.publisher.publish(twist)

    def require_safe(self):
        a = self.arm
        if (a.parking_engaged or a.report.get("held_fruit") or a.transit_status is not True
                or time.monotonic() - a.transit_status_received > .5
                or time.monotonic() - a.joint_receipt > .5
                or any(not abs(a.joints.get(n, math.inf) - q) < .02 for n, q in zip(JOINTS, STOW))):
            raise RuntimeError("Driving requires fresh stowed-arm feedback and an empty locked gripper")
        if self.contacts:
            raise RuntimeError(f"Chassis contacted the orchard wood: {sorted(self.contacts)}")

    def checked_steering(self, xy, yaw, speed, yaw_rate, arc, sign, heading_offset, *, lookahead=LOOKAHEAD_M):
        distance = sign * lookahead
        command = (speed, yaw_rate)
        wanted = preview_arc(xy, yaw, *command, length=distance)
        if blocked_segment(self.grid, wanted, self.hull) is None:
            return command
        if self.steer_with_clearance:
            limit = .92 / self.radius
            curvature = yaw_rate / speed
            options = (limit * i / 24 for i in range(-24, 25))
            for candidate in sorted(options, key=lambda value: abs(value - curvature)):
                rate = speed * candidate
                path = preview_arc(xy, yaw, speed, rate, length=distance)
                tail_x, tail_y, tail_yaw = path[-1]
                _, side, heading = arc.project((tail_x, tail_y), tail_yaw + heading_offset)
                if (abs(side) <= TRACK_M and abs(heading) <= TRACK_RAD
                        and blocked_segment(self.grid, path, self.hull) is None):
                    return speed, rate
        raise RuntimeError("Steering prediction leaves the protected map clearance")

    def follow(self, name, route):
        way = route["path"]
        radius = self.radius
        direction = route.get("direction", "forward")
        if direction not in ("forward", "reverse") or blocked_segment(self.grid, way, self.hull) is not None:
            raise RuntimeError("No checked lane for this station leg")
        sign = 1 if direction == "forward" else -1
        heading_offset = 0. if sign == 1 else math.pi
        start = (*way[0][:2], way[0][2] + heading_offset)
        arc = ForwardArc(start, route["arc_length_m"], route["curvature_m_inv"], radius)
        self.arm.wait_observation()
        if self.odom is None or any(error > limit for error, limit in zip(
                pose_error(*self.odom[1:3], way[0]), (POSITION_M, HEADING_RAD), strict=True)):
            raise RuntimeError("The measured start does not match the audited drive corridor")
        begin = self.arm.get_clock().now().nanoseconds / 1e9
        deadline = time.monotonic() + 65.
        self.arm.event("park_drive_started", leg=name, direction=direction, start=way[0], goal=way[-1])
        last_stamp, measured, samples, braking = -1., [], [], False
        last_good = time.monotonic()
        try:
            while time.monotonic() < deadline:
                rclpy.spin_once(self.arm, timeout_sec=.04)
                clock = self.arm.get_clock().now().nanoseconds / 1e9
                self.require_safe()
                stamp, xy, yaw, twist = self.odom
                # Gazebo's /clock and /odom arrive on different schedules. A
                # bad sample commands zero immediately; never drive on it.
                age = clock - stamp
                if not -.13 <= age <= .22 or stamp <= last_stamp:
                    if not -.13 <= age <= .22 or time.monotonic() - last_good > .22:
                        self.command()
                    if time.monotonic() - last_good > .45:
                        raise TimeoutError(f"Stale simulated odometry while docking: clock minus stamp={age:.3f} s")
                    continue
                last_good = time.monotonic()
                last_stamp = stamp
                measured.append([*xy, yaw])
                heading = yaw + heading_offset
                travel_twist = (sign * twist[0], twist[1])
                arc_coordinate = arc.project(xy, heading)
                samples.append([stamp, *xy, yaw, *twist, *arc_coordinate])
                if blocked_segment(self.grid, [measured[-1]], self.hull) is not None:
                    raise RuntimeError("Measured chassis left the protected map clearance")
                if braking:
                    self.command()
                    if capture_egress(xy, yaw, twist, way[-1], way[0]):
                        return dict(direction=direction, start=measured[0], stop=measured[-1], goal=way[-1],
                                    trajectory=measured, position_heading_error=pose_error(xy, yaw, way[-1]),
                                    trunk_contacts=len(self.contacts), elapsed_sim_s=clock - begin)
                    if not arc.can_brake(xy, heading, travel_twist) and abs(twist[0]) < .007:
                        raise RuntimeError("Stopped outside the dock position or heading tolerance")
                    continue
                try:
                    command = arc.command(xy, heading, travel_twist)
                except ValueError as error:
                    raise RuntimeError(f"{error}: progress/lateral/heading={arc_coordinate}, twist={twist}") from error
                if command is None:
                    braking = True
                    if blocked_segment(self.grid, braking_arc(xy, yaw, *twist), self.hull) is not None:
                        raise RuntimeError("Stopping prediction leaves the protected map clearance")
                    self.command()
                else:
                    speed, yaw_rate = command
                    cap = .075 if sign == 1 else self.reverse_speed_m_s
                    scale = min(1., cap / speed)
                    controlled = (sign * speed * scale, yaw_rate * scale)
                    try:
                        controlled = self.checked_steering(xy, yaw, *controlled, arc, sign, heading_offset)
                    except RuntimeError:
                        if (not self.steer_with_clearance or
                                blocked_segment(self.grid, braking_arc(xy, yaw, *twist), self.hull) is not None):
                            raise
                        if arc.can_brake(xy, heading, travel_twist):
                            braking = True
                            self.command()
                            continue
                        # Preserve the forward driving preview horizon when creeping.
                        scale = min(1., .04 / abs(controlled[0]))
                        slow = (controlled[0] * scale, controlled[1] * scale)
                        distance = LOOKAHEAD_M * abs(slow[0]) / .075
                        controlled = self.checked_steering(xy, yaw, *slow, arc, sign, heading_offset,
                                                           lookahead=distance)
                    self.command(*controlled)
            raise TimeoutError(f"{name} did not settle inside the dock tolerance")
        finally:
            self.command()
            path = self.arm.output.parent / f"drive_{name}_odometry.json"
            path.write_text(json.dumps({"fields": ["sim_s", "x_m", "y_m", "yaw_rad", "vx_m_s", "wz_rad_s",
                                                    "progress_m", "lateral_m", "heading_error_rad"],
                                        "samples": samples, "trunk_contacts": sorted(self.contacts)}) + "\n")
