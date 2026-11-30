"""Test a screened park and score the selected fruit in an isolated parked Gazebo run."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import rclpy

from agribot_hil_apple.independent_orchard import IndependentOrchardHarvester
from agribot_hil_apple.manual_orchard_fruit import DYNAMIC_BASE, LocalFruitActivation
from agribot_hil_apple.manual_orchard_scene import configured_world, OrchardBranches
from agribot_hil_apple.orbot_manual_route import harvest_stop
from experiments.apple_vision_rl import full_local as engine
from experiments.apple_vision_rl.simulate import gazebo


def prepare_parked_world(world, view=None):
    doc = ET.parse(world)
    car = doc.find("world/model[@name='hil_ackermann']")
    for link in car.findall("link"):
        for sensor in link.findall("sensor"):
            if sensor.get("type") != "contact" and not sensor.get("name", "").startswith(("orbot_", "wrist")):
                link.remove(sensor)
    for uri in car.iter("uri"):
        if uri.text.startswith("package://"):
            pkg, relative = uri.text.removeprefix("package://").split("/", 1)
            uri.text = Path(get_package_share_directory(pkg), relative).resolve(strict=True).as_uri()
    if view is not None:
        x, y, yaw = view
        c, s = math.cos(yaw), math.sin(yaw)
        eye_x, eye_y, eye_z = x - .23 * c - 1.13 * s, y - .23 * s + 1.13 * c, 1.06
        dx, dy = x + .35 * c - eye_x, y + .35 * s - eye_y
        pitch = math.atan2(eye_z - .50, math.hypot(dx, dy))
        gui = doc.find("world/gui")
        if gui is None:
            gui = ET.SubElement(doc.find("world"), "gui")
        camera = gui.find("camera")
        if camera is None:
            camera = ET.SubElement(gui, "camera", name="orchard_demo")
        camera_pose = camera.find("pose")
        if camera_pose is None:
            camera_pose = ET.SubElement(camera, "pose")
        camera_pose.text = f"{eye_x} {eye_y} {eye_z} 0 {pitch} {math.atan2(dy, dx)}"
    doc.write(world, encoding="unicode")


def run(args):
    if os.environ.get("ROS_LOCALHOST_ONLY") != "1" or not os.environ.get("ROS_DOMAIN_ID"):
        raise RuntimeError("Use a dedicated loopback-only ROS domain for this Gazebo test")
    if os.environ.get("ROS_DISCOVERY_SERVER"):
        raise RuntimeError("Remote discovery is not supported in this parked test")
    source = Path(os.environ["AGRIBOT_HIL_SCENE_ROOT"])
    move_group = Path(get_package_share_directory("moveit_ros_move_group")).parents[1]
    move_group /= "lib/moveit_ros_move_group/move_group"
    access, leg, drive_report = None, None, {}
    if args.access:
        from .audit_rehang_access import reverse_ingress
        from .mobile_station import StationDriver, monitor_chassis

        access = json.loads(args.access.read_text())
        if access["site"] != args.site:
            raise ValueError("Mobile station audit must refer to the requested fruit")
        parks = [row["pose"] for row in access["candidates"]]
    else:
        manifest = json.loads(args.rehang.read_text())
        requested, = [row for row in manifest["moves"] if row["site"] == f"background_{args.site}"]
        parks = requested["screened_parking"]
    if not 0 <= args.rank < len(parks):
        raise ValueError("Unknown screened park")
    x, y, yaw = parks[args.rank]
    start = (x, y, yaw)
    if access:
        leg = access["candidates"][args.rank]
        start = leg["approach"]["path"][0]
    args.output.mkdir(parents=True, exist_ok=False)
    scene = args.output / "scene"
    world = configured_world(source, scene, args.vehicle, (*start[:2], .1325, start[2]),
                             published_urdf=source / "vehicle.urdf",
                             fixed_parking=Path(os.environ["AGRIBOT_ORBOT_FIXED_PARKING"]), rehang=args.rehang)
    prepare_parked_world(world, (x, y, yaw) if args.gui else None)
    if access:
        monitor_chassis(world)
    env = dict(os.environ, AGRIBOT_HIL_SCENE_ROOT=str(scene))
    rclpy.init()
    try:
        with ExitStack() as stack:
            server, gaze_env = stack.enter_context(gazebo(scene, args.output / "gazebo.log", factory=True))
            for name, command in (
                ("observer", [sys.executable, "-m", "agribot_hil_apple.fruit_observer",
                              "--ros-args", "-p", "use_sim_time:=true"]),
                ("servo", [sys.executable, "-m", "agribot_hil_apple.arm_servo",
                           "--ros-args", "-r", "/clock:=/apple_rl/arm_clock"]),
                ("state", ["ros2", "run", "robot_state_publisher", "robot_state_publisher", str(scene / "vehicle.urdf"),
                           "--ros-args", "-p", "use_sim_time:=true"]),
                ("moveit", [str(move_group), "--ros-args", "--params-file", str(scene / "rdk/arm_moveit.yaml")]),
            ):
                stack.enter_context(engine.managed(name, command, args.output, env))
            viewer = engine.open_viewer(stack, args.output, gaze_env, 0.) if args.gui else None
            arm = IndependentOrchardHarvester(scene / "rdk", args.output / "harvest.json", manual_orchard=True)
            try:
                driver = StationDriver(arm, access, world) if access else None
                deadline = time.monotonic() + 35.
                while not (arm.received and arm.joint_receipt and arm.get_clock().now().nanoseconds > 1e9):
                    if time.monotonic() > deadline:
                        raise TimeoutError("Gazebo did not produce advancing clock, joint and fruit observations")
                    rclpy.spin_once(arm, timeout_sec=.1)
                if driver:
                    arm.prepare_for_transit()
                    drive_report["approach"] = driver.follow("approach", leg["approach"])
                arm.parking_fixture(True)
                base = arm.wait_observation()["base_in_world"]
                LocalFruitActivation(world).activate_near(arm, base)
                mesh = OrchardBranches(world).save_near(base, args.output / "branches.json")
                if viewer is not None:
                    time.sleep(args.preview_seconds)
                arm.transit_hold(False)
                harvest_stop(arm, mesh, SimpleNamespace(version=1), 1, args.output)
                if driver and not arm.report.get("held_fruit"):
                    arm.prepare_for_transit()
                    arm.parking_fixture(False)
                    exit_leg = reverse_ingress(leg["approach"]) if args.reverse_egress else leg["exit"]
                    drive_report["exit"] = driver.follow("exit", exit_leg)
            finally:
                scored = f"harvest_apple_{DYNAMIC_BASE + args.site}"
                harvested = arm.report["harvested"]
                try:
                    if arm.parking_engaged and not arm.report.get("held_fruit"):
                        arm.prepare_for_transit()
                        arm.parking_fixture(False)
                finally:
                    result = {"screened_park_index": args.rank, "site": scored, "verified_tray": scored in harvested,
                              "harvested": harvested, "ready_to_drive": not arm.parking_engaged
                              and not arm.report.get("held_fruit") and arm.transit_status is True}
                    if access:
                        result["mobile_legs"] = sorted(drive_report)
                        (args.output / "drive.json").write_text(json.dumps(drive_report, indent=2) + "\n")
                    (args.output / "verification.json").write_text(json.dumps(result) + "\n")
                    print(json.dumps(result), flush=True)
                    arm.destroy_node()
                    if viewer is not None:
                        end = time.monotonic() + args.show_seconds
                        while viewer.poll() is None and server.poll() is None and time.monotonic() < end:
                            time.sleep(.25)
    finally:
        rclpy.try_shutdown()
    return 0 if result["verified_tray"] and result["ready_to_drive"] and (
        not access or len(drive_report) == 2) else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rehang", type=Path, required=True)
    p.add_argument("--vehicle", type=Path, required=True)
    p.add_argument("--output", type=lambda v: Path(v).resolve(), required=True)
    p.add_argument("--site", type=int, required=True)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--access", type=Path, help="Drive the local ingress and egress from a chassis clearance audit")
    p.add_argument("--reverse-egress", action="store_true", help="Retrace the audited approach in reverse")
    p.add_argument("--gui", action="store_true")
    p.add_argument("--preview-seconds", type=float, default=0.)
    p.add_argument("--show-seconds", type=float, default=0.)
    args = p.parse_args()
    waits = args.preview_seconds, args.show_seconds
    if not all(math.isfinite(t) and t >= 0. for t in waits) or (any(waits) and not args.gui):
        p.error("Nonnegative viewing intervals require --gui")
    if args.reverse_egress and not args.access:
        p.error("--reverse-egress requires --access")
    sys.exit(run(args))
