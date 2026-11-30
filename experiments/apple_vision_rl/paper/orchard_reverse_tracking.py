"""Run an isolated Ackermann/MPPI reversal against actual Gazebo chassis feedback."""

import argparse
from contextlib import ExitStack
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .mobile_map import Grid, blocked_segment
from .orchard_base_reverse_preflight import CASES, DOMAIN, motion


SCHEMA = "original-orchard-closed-loop-reverse-tracking-v1"
MAX_DRIVE = {1: .20, -1: .16}
STOP_S = .55
XY_ERROR_M = .16
YAW_ERROR_RAD = .17
EXPECTED = {"straight_ahead": [1], "straight_behind": [-1],
            "forward_then_backward": [1, -1], "backward_offset": [-1]}


def planar(row):
    from scipy.spatial.transform import Rotation

    return [float(row[0]), float(row[1]), float(Rotation.from_quat(row[3:]).as_euler("xyz")[2])]


def path_pose(message):
    pose = message.pose
    return [pose.position.x, pose.position.y, 2.*math.atan2(pose.orientation.z, pose.orientation.w)]


def split_path(path):
    legs, sign, previous = [], None, None
    for item in path.poses:
        if previous is None:
            previous = item
            continue
        a, b = path_pose(previous), path_pose(item)
        d = math.dist(a[:2], b[:2])
        if d < 1.e-5:
            if abs(math.remainder(b[2]-a[2], math.tau)) > .07:
                raise ValueError("Ackermann path contains an in-place heading change")
            continue
        summary = motion([a, b])
        next_sign = 1 if summary["forward_m"] else -1 if summary["reverse_m"] else 0
        if not next_sign:
            raise ValueError("Ambiguous travel direction in the native Smac path")
        if next_sign != sign:
            leg = deepcopy(path)
            leg.poses = [previous]
            sign = next_sign
            legs.append((sign, leg))
        legs[-1][1].poses.append(item)
        previous = item
    return legs


def private_profile(path):
    nav = yaml.safe_load(path.read_text())
    planner = nav["planner_server"]["ros__parameters"]["GridBased"]
    if planner["motion_model_for_search"] != "DUBIN":
        raise ValueError("Only the original forward profile may seed this comparison")
    planner["motion_model_for_search"] = "REEDS_SHEPP"
    controller = nav["controller_server"]["ros__parameters"]
    base = controller["FollowPath"]
    if base["motion_model"] != "Ackermann" or base["vx_min"] != 0.:
        raise ValueError("The simulated controller must start from the stock Ackermann profile")
    base["vx_max"] = MAX_DRIVE[1]
    base["GoalAngleCritic"]["enabled"] = True
    base["PathAlignCritic"]["use_path_orientations"] = True
    reverse = deepcopy(base)
    reverse.update(vx_min=-MAX_DRIVE[-1], vx_max=.0, vx_std=.085)
    reverse["PreferForwardCritic"]["enabled"] = False
    reverse["PathAngleCritic"]["forward_preference"] = False
    controller["BackPath"] = reverse
    controller["controller_plugins"] = ["FollowPath", "BackPath"]
    controller["goal_checker"].update(xy_goal_tolerance=.105, yaw_goal_tolerance=.15, stateful=False)
    path.write_text(yaml.safe_dump(nav, sort_keys=False))
    return json.loads(nav["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])


def remove_arm_cameras(scene):
    path = scene/"world.sdf"
    tree = ET.parse(path)
    world = tree.getroot().find("world")
    vehicle = world.find("model[@name='hil_ackermann']")
    for link in vehicle.findall("link"):
        for node in link.findall("sensor"):
            link.remove(node)
    world.find("physics/real_time_update_rate").text = "1000"
    tree.write(path, encoding="utf-8")


def stopped(bridge, wall_seconds=14.):
    deadline, first, last, samples = time.monotonic()+wall_seconds, None, None, []
    while time.monotonic() < deadline:
        row, _ = bridge.sample()
        if row is None or time.monotonic()-row.received_at > .4 or (last and row.stamp_ns <= last.stamp_ns):
            time.sleep(.02)
            continue
        if (abs(row.twist[0]) > .020 or abs(row.twist[1]) > .035 or
                (first and math.dist(first.pose[:2], row.pose[:2]) > .010) or
                (last and row.stamp_ns-last.stamp_ns > 160_000_000)):
            first, last, samples = None, row, []
            continue
        first, last = first or row, row
        samples.append(dict(stamp_ns=row.stamp_ns, pose=planar(row.pose), twist=row.twist))
        if row.stamp_ns-first.stamp_ns >= STOP_S*1e9 and len(samples)>=5:
            return samples
    raise RuntimeError("Before changing direction require advancing, stable actual wheel odometry at zero drive")


def track(nav, bridge, leg, sign):
    import rclpy
    from action_msgs.msg import GoalStatus
    from agribot_hil_apple.navigation import SimulationDeadline, TerminalProgress
    from nav2_msgs.action import FollowPath

    critic = "FollowPath" if sign>0 else "BackPath"
    endpoint = path_pose(leg.poses[-1])
    progress = TerminalProgress(patience=14.)

    def feedback(message):
        sample, _ = bridge.sample()
        if sample is not None:
            progress.update(float(message.feedback.distance_to_goal), math.dist(sample.pose[:2], endpoint[:2]),
                            nav.get_clock().now().nanoseconds/1.e9)

    goal, status = None, None
    if not nav.controller.wait_for_server(timeout_sec=10.):
        raise RuntimeError("Native MPPI server did not start")
    bridge.direction, bridge.inhibit = sign, None
    bridge.permit(True)
    try:
        goal = nav.wait(nav.controller.send_goal_async(FollowPath.Goal(
            path=leg, controller_id=critic, goal_checker_id="goal_checker"), feedback_callback=feedback), 10.)
        if not goal.accepted:
            raise RuntimeError(f"Native controller rejected the {critic} leg")
        future = goal.get_result_async()
        deadline = SimulationDeadline(58., nav.get_clock().now().nanoseconds/1e9, time.monotonic())
        while not future.done():
            rclpy.spin_once(nav, timeout_sec=.075)
            now = nav.get_clock().now().nanoseconds/1e9
            if bridge.inhibit is not None:
                raise RuntimeError(f"Unsafe requested drive: {bridge.inhibit}")
            if progress.expired(now):
                raise RuntimeError("Measured terminal progress stalled in the signed track")
            deadline.check(now, time.monotonic())
        status = future.result().status
        if status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError(f"Native {critic} returned status {status}")
    finally:
        bridge.permit(False)
        if goal is not None and goal.accepted and status is None:
            nav.wait(goal.cancel_goal_async(), 4.)
    return critic


def measured_check(trace, begin, end, endpoints, sign, grid, footprint):
    data = [r for r in trace if begin < r["sim_time_sec"] <= end]
    if len(data) < 8:
        raise RuntimeError("No actual post-authorization chassis trace")
    samples = [planar(r["pose"]) for r in data]
    points = np.asarray(endpoints)[:, :2]
    errors = np.linalg.norm(np.asarray(samples)[:,None,:2]-points[None,:,:], axis=-1).min(axis=1)
    distances = motion(samples)
    elapsed = data[-1]["sim_time_sec"]-data[0]["sim_time_sec"]
    same, opposite = ("forward_m", "reverse_m") if sign > 0 else ("reverse_m", "forward_m")
    planned = motion(endpoints)[same]
    correct = sum(r["permitted"] and sign*r["drive_command"][0] > .035 and sign*r["measured_twist"][0] > .027 for r in data)
    actual_end = samples[-1]
    err = math.dist(actual_end[:2], endpoints[-1][:2])
    yaw_error = abs(math.remainder(actual_end[2]-endpoints[-1][2], math.tau))
    return dict(accepted=(correct>=5 and distances[same]>=.74*planned and distances[opposite]<=.085 and
                err<=XY_ERROR_M and yaw_error<=YAW_ERROR_RAD and float(errors.max())<=.19 and
                blocked_segment(grid,samples,footprint) is None), measured=distances, commanded_and_observed=correct,
                duration_sim_s=elapsed, peak_cross_track_m=float(errors.max()), endpoint_error_m=err, yaw_error_rad=yaw_error,
                peak_abs_speed_mps=max(abs(r["measured_twist"][0]) for r in data),
                samples=len(data), allowed_speed_mps=MAX_DRIVE[sign])


def experiment(fixed_path, planning_path, out, case):
    import full_local as engine
    import rclpy
    from geometry_msgs.msg import Twist

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY")) != (DOMAIN,"1") or os.environ.get("ROS_DISCOVERY_SERVER"):
        raise RuntimeError("Never run this experiment on hardware or a shared domain")
    fixed, proof = read(fixed_path),read(planning_path)
    require_hashes(fixed["inputs"]|proof["inputs"])
    if not proof["qualified"] or not proof["results"]["REEDS_SHEPP"][case]["clear"]:
        raise ValueError("Use only a checked original-map path scenario")
    start, goals = CASES[case]
    grid = Grid.read(Path(fixed["map"]))
    out.mkdir(parents=True, exist_ok=False)
    scene = out/"scene"
    engine.prepare(Path(fixed["source"]),scene,True,park_pose=start)
    remove_arm_cameras(scene)
    config = scene/"rdk/nav2.yaml"
    footprint = private_profile(config)
    pins = fingerprints([Path(__file__), fixed_path, planning_path, config, scene/"world.sdf", grid.path, grid.image_path])
    save(out/"protocol.json",dict(case=case,start=start,goals=goals,inputs=pins,scope="software-only stationary-arm independent chassis comparison"))

    class SignedBridge(engine.SimNavigation):
        direction, inhibit = 0, None

        def on_command(self, msg):
            vx, wz = msg.linear.x, msg.angular.z
            if self.allowed and (not np.isfinite([vx,wz]).all() or self.direction*vx<-.012 or
                                 abs(vx)>MAX_DRIVE[self.direction]+.003):
                self.inhibit = [vx,wz] if np.isfinite([vx,wz]).all() else "nonfinite"
                self.permit(False)
                self.drive.publish(Twist())
                return
            super().on_command(msg)

    trace_path = out/"nav_truth.jsonl"
    legs_out = []
    with ExitStack() as stack:
        rclpy.init(args=["--ros-args","-r","/fastlivo_rtk/ready:=/apple_rl/base/ready",
                         "-r","/fastlivo_rtk/odometry:=/apple_rl/base/map_pose"])
        stack.callback(rclpy.try_shutdown)
        _, env = stack.enter_context(engine.gazebo(scene,out/"gazebo.log"))
        for package,name,args in (("nav2_map_server","map_server",["-p",f"yaml_filename:={grid.path}"]),
            ("nav2_planner","planner_server",[]),("nav2_controller","controller_server",["-r","cmd_vel:="+engine.NAV_CMD])):
            stack.enter_context(engine.managed(name,["ros2","run",package,name,"--ros-args","--params-file",str(config),*args],out,env))
        stack.enter_context(engine.managed("nav_lifecycle",["ros2","run","nav2_lifecycle_manager","lifecycle_manager",
            "--ros-args","-p","autostart:=true","-p","use_sim_time:=true","-p","bond_timeout:=40.0",
            "-p","node_names:=[map_server,planner_server,controller_server]"],out,env))
        handle = stack.enter_context(trace_path.open("x",buffering=1))
        with patch.object(engine,"SimNavigation",SignedBridge):
            bridge = stack.enter_context(engine.navigation_bridge(handle))
        nav = engine.Navigator()
        stack.callback(nav.destroy_node)
        nav.wait_ready(timeout=45.)
        begin = stopped(bridge)
        if math.dist(begin[-1]["pose"][:2],start[:2]) > .10:
            raise RuntimeError("The actual Gazebo start is outside the frozen corridor")
        path = nav.plan(goals)
        legs = split_path(path)
        if [sign for sign,_ in legs] != EXPECTED[case]:
            raise RuntimeError("The fresh native plan does not match the registered travel mode sequence")
        native = [[path_pose(p) for p in leg.poses] for _,leg in legs]
        if any(blocked_segment(grid,points,footprint) is not None for points in native):
            raise RuntimeError("The swept path crosses an occupied or unknown original map cell")
        save(out/"native_path.json",dict(directions=[sign for sign,_ in legs],legs=native))
        for i, (sign,leg) in enumerate(legs):
            profile = track(nav,bridge,leg,sign)
            end = stopped(bridge)
            with trace_path.open() as file:
                trace = [json.loads(line) for line in file if line.endswith("\n")]
            stats = measured_check(trace,begin[-1]["stamp_ns"]/1e9,end[-1]["stamp_ns"]/1e9,native[i],sign,grid,footprint)
            row = dict(direction=sign,profile=profile,before=begin,after=end,metrics=stats)
            save(out/f"leg_{i:02d}.json",row)
            legs_out.append(row)
            print(json.dumps(dict(case=case,leg=i,direction=sign,accepted=stats["accepted"],
                                  distance=stats["measured"],error_m=stats["endpoint_error_m"])),flush=True)
            if not stats["accepted"]:
                raise RuntimeError("Insufficient verified signed motion; do not authorize a subsequent leg")
            begin = end
    require_hashes(pins)
    save(out/"verified_tracking.json",dict(schema=SCHEMA,scope="isolated original-world physics; no physical vehicle test",case=case,
        legs=legs_out,inputs=pins|fingerprints([trace_path,out/"native_path.json",out/"protocol.json"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("fixed", "planning", "output"):
        p.add_argument("--"+key,type=lambda s: Path(s).resolve(),required=True)
    p.add_argument("--case",choices=tuple(CASES),required=True)
    a = p.parse_args()
    experiment(a.fixed,a.planning,a.output,a.case)
