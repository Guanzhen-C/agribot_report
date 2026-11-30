"""Verify simulated chassis approach, guarded SmolVLA harvest and cargo transit."""

import argparse
from collections import Counter
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from lifecycle_msgs.msg import State, Transition
from lifecycle_msgs.srv import ChangeState, GetState
from nav2_msgs.action import FollowPath
from scipy.spatial.transform import Rotation
import yaml

from agribot_hil_apple.arm_preflight import JOINTS, STOW
from agribot_hil_apple.harvest import world_to_base
from agribot_hil_apple.navigation import PathProgress, SimulationDeadline, TerminalProgress
from full_local import LocalMission, navigation_bridge, prepare, start_stack
from gazebo_video import mount_spectator, record_video
from parked_scene import words
from sim_feedback import feedback_veto, transit_veto
from task_vla_wire import RESEARCH_SCHEMA, STATE_DIMS
from vla_wire import connect_vla
from .active_views import OFFSETS as OBSERVATION_OFFSETS
from .cargo_curve import CORRIDOR_M, CargoCurve, braking_arc, corridor_distances, preview_arc
from .catalog import file_hash
from .chain_collect import mesh_cache
from .collect import read, save, simulation_slot
from .joint_stations import displacement, footprint_rectangle
from .mobile_contacts import mount_contacts, record_contacts
from .mobile_map import Grid, blocked_segment
from .repark import FOOTPRINT_PAD_M, STEPS_M, VIEW_MARGIN_PX, VIEW_REACH_M, proposals, reacquire, short_drive_command
from .terminal_stop import (ANGULAR_STOP_RADPS, HEADING_RAD, LINEAR_STOP_MPS, POSITION_M, TRAVEL_M,
                            beyond_egress_limit, bounded_brake, capture_egress, pose_error)


PARKING_PROFILE = {"goal_checker.xy_goal_tolerance": .045, "goal_checker.yaw_goal_tolerance": .075,
                   "FollowPath.vx_max": .12,
                   "FollowPath.GoalAngleCritic.enabled": True,
                   "FollowPath.PathAlignCritic.use_path_orientations": True}
TIGHT_TRACKING = {"FollowPath.vx_std": .045, "FollowPath.wz_std": .04,
                  "FollowPath.PathAlignCritic.cost_weight": 8.,
                  "FollowPath.GoalCritic.threshold_to_consider": .55,
                  "FollowPath.GoalAngleCritic.cost_weight": 6.}
WOOD_CONTACT_BAND = (-.12, .36)


def valid_leg(first, last):
    return all(math.isfinite(v) for v in [*first, *last]) and 1. <= math.dist(first[:2], last[:2]) <= 8.


def prepare_mobile(catalogue, args, scene):
    chain = dict(weights=str(args.chain.resolve()), order="learned", budget=args.budget, ik_sec=.32, plan_sec=.75)
    if args.overview_first:
        chain["overview_first"] = True
    if args.ik_priority:
        chain["ik_priority"] = True
    if args.evidence_guided_retry:
        chain["evidence_guided_retry"] = True
    if args.visual_fit is not None:
        source = args.visual_fit.resolve()
        chain["visual_target"] = dict(fit=str(source), variant=args.visual_variant, fit_sha256=file_hash(source / "fit.json"),
                                      paired_instructions=args.context_site is not None)
        if args.pair_anchor is not None:
            from .visual_tracks import ANCHOR_SCHEMA

            anchor = read(args.pair_anchor)
            if (anchor["schema"] != ANCHOR_SCHEMA or anchor["park"] != args.park or
                    anchor["detector_fit_sha256"] != chain["visual_target"]["fit_sha256"] or
                    any(file_hash(Path(path)) != sha for path, sha in anchor["provenance"].items())):
                raise ValueError("Use an unchanged measured optical lock from this same declared park and detector")
            chain["visual_target"]["recorded_anchor"] = dict(path=str(args.pair_anchor.resolve()), sha256=file_hash(args.pair_anchor),
                                                              points_in_map=anchor["points_in_map"])
    sites = [args.site] if args.context_site is None else sorted([args.site, args.context_site])
    manifest = prepare(Path(catalogue["source"]), scene, False, args.park, True,
                       wood_cache=Path(catalogue["wood_cache"]), paper_sites=sites, paper_chain=chain,
                       extra_wood_margin=(max(STEPS_M) if args.repark else 0.)+
                       (OBSERVATION_OFFSETS[-1] if args.active_observe else 0.))
    x, y, yaw = args.start
    z = manifest["spawn"][2]
    profile = PARKING_PROFILE | (TIGHT_TRACKING if args.tight_tracking else {})
    manifest.update(spawn=[x, y, z, yaw], mobile_research=dict(start=args.start, park=args.park, exit=args.exit,
                                                            parking_profile=profile,
                                                            verify_map_path=args.verify_map_path,
                                                            observed_egress=args.observed_egress,
                                                            predictive_egress_stop=args.predictive_egress_stop,
                                                            cargo_pose_curve=args.cargo_pose_curve,
                                                            parked_only=args.parked_only, instruction_side=args.instruction_side,
                                                            repark=args.repark, observe_start=args.observe_start,
                                                            short_straight=args.short_straight, active_observe=args.active_observe,
                                                            adaptive_stow=args.adaptive_stow, transit_relative_selection=args.transit_relative_selection,
                                                            holding="controller stop and physical parking fixture"))
    if args.view_fit is not None:
        from .view_q import MODEL_SCHEMA

        directory = args.view_fit.resolve()
        settings = read(directory / "fit.json")
        choice = settings["variants"]["matched_view_q"]["selected"]
        path = (directory / choice["path"]).resolve()
        if (settings["schema"] != MODEL_SCHEMA or settings["detector_fit_sha256"] != chain["visual_target"]["fit_sha256"] or
                path.parent != directory or file_hash(path) != choice["sha256"]):
            raise ValueError("Use a sealed observation policy fitted with the declared detector")
        manifest["mobile_research"]["active_view_weights"] = dict(path=str(path), sha256=choice["sha256"])
    if args.pregrasp_retry:
        manifest["paper_pregrasp_retry"] = True
    if args.timing_variant is not None:
        config = dict(variant=args.timing_variant)
        if args.timing_head is not None:
            config.update(head=str(args.timing_head.resolve()), head_sha256=file_hash(args.timing_head))
        manifest["paper_approach_timing"] = config
    nav_path = scene / "rdk/nav2.yaml"
    settings = yaml.safe_load(nav_path.read_text())
    costmap = settings["global_costmap"]["global_costmap"]["ros__parameters"]
    footprint = json.loads(costmap["footprint"])
    base_map = Grid.read(scene / "rdk/map.yaml")
    grid = Grid.read(args.full_map) if args.full_map is not None else base_map
    installed_crop = grid.verify_parent(base_map) if args.full_map is not None else None
    stops = [args.start, args.park]+([args.exit] if args.exit is not None else [])
    for role, stop in zip(("start", "park", "exit")[:len(stops)], stops, strict=True):
        if not grid.covers_footprint(stop, footprint):
            raise ValueError(f"The declared {role} footprint is not entirely free on the real orchard map")
    manifest["mobile_research"]["map"] = grid.crop_route(stops, scene / "navigation_map") | dict(
        installed_crop=installed_crop, footprint=footprint)
    map_info = manifest["mobile_research"]["map"]
    selected_map = Path(map_info["research_yaml"])
    crop = Grid.read(selected_map)
    roles = ("start", "park", "exit")[:len(stops)]
    if args.wood_overlay:
        verts, faces = mesh_cache(Path(catalogue["source"]), Path(catalogue["wood_cache"]))
        combined, projection = crop.collision_projection(verts, faces, WOOD_CONTACT_BAND)
        combined.save(scene / "navigation_map/map.pgm")
        map_info["wood_projection"] = projection | dict(after_sha256=file_hash(crop.image_path),
                                                        wood_cache_sha256=file_hash(Path(catalogue["wood_cache"])))
        crop = Grid.read(selected_map)
    map_info["declared_pose_free"] = {role: crop.covers_footprint(stop, footprint)
                                      for role, stop in zip(roles, stops, strict=True)}
    settings["planner_server"]["ros__parameters"]["GridBased"]["allow_unknown"] = False
    nav_path.write_text(yaml.safe_dump(settings, sort_keys=False))
    world_file = scene / "world.sdf"
    world = ET.parse(world_file)
    vehicle = world.find("./world/model[@name='hil_ackermann']")
    if vehicle is None or vehicle.find("pose") is None:
        raise ValueError("The private world does not contain the research vehicle")
    vehicle.find("pose").text = words([x, y, z, 0., 0., yaw])
    if args.diagnostic_overview_yaw is not None:
        from .park_view import orient_private_camera

        orient_private_camera(vehicle, manifest, args.diagnostic_overview_yaw)
    if args.record_video:
        gazebo_world = world.find("world")
        mount_spectator(gazebo_world, args.park)
        sensor = gazebo_world.find("model[@name='apple_video_spectator']/link/sensor")
        px, py, heading = args.park
        eye = [px+4.*math.sin(heading), py-4.*math.cos(heading), 2.1]
        dx, dy, dz = px-eye[0], py-eye[1], .35-eye[2]
        sensor.find("pose").text = words([*eye, 0., math.atan2(-dz, math.hypot(dx,dy)), math.atan2(dy, dx)])
        sensor.find("camera/horizontal_fov").text = "1.12"
    contact_topics = mount_contacts(vehicle) if args.record_contacts else []
    manifest["mobile_research"]["contact_topics"] = contact_topics
    world.write(world_file, encoding="utf-8")
    save(scene / "rdk/mission.json", manifest)
    return map_info, contact_topics


def activate_navigation(nav, event):
    for server in ("map_server", "planner_server", "controller_server"):
        get = nav.create_client(GetState, f"/{server}/get_state")
        change = nav.create_client(ChangeState, f"/{server}/change_state")
        try:
            if not get.wait_for_service(timeout_sec=8.) or not change.wait_for_service(timeout_sec=8.):
                raise RuntimeError(f"Missing lifecycle service: {server}")
            deadline = time.monotonic()+40.
            for before, after, transition in (
                (State.PRIMARY_STATE_UNCONFIGURED, State.PRIMARY_STATE_INACTIVE, Transition.TRANSITION_CONFIGURE),
                (State.PRIMARY_STATE_INACTIVE, State.PRIMARY_STATE_ACTIVE, Transition.TRANSITION_ACTIVATE),
            ):
                sent = False
                while time.monotonic() < deadline:
                    future = get.call_async(GetState.Request())
                    try:
                        state = nav.wait(future, 1.).current_state.id
                    except TimeoutError:
                        future.cancel()
                        continue
                    if state == after:
                        event("mobile_nav_state_confirmed", server=server, state=state)
                        break
                    if state != before or sent:
                        rclpy.spin_once(nav, timeout_sec=.15)
                        continue
                    request = ChangeState.Request(transition=Transition(id=transition))
                    pending = change.call_async(request)
                    sent = True
                    try:
                        if not nav.wait(pending, 4.).success:
                            raise RuntimeError(f"{server} rejected lifecycle transition {transition}")
                    except TimeoutError:
                        # A transition can succeed even if its DDS response is lost.
                        pending.cancel()
                else:
                    raise TimeoutError(f"{server} did not reach lifecycle state {after}")
        finally:
            nav.destroy_client(change)
            nav.destroy_client(get)


class MobilePick(LocalMission):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.manifest.get("paper_approach_timing") is not None:
            self.harvester.pick = self.timing_pick

    def make_pick(self, candidate):
        from task_vla_rollout import WholePick

        arm = self.harvester
        config = self.manifest.get("paper_approach_timing")
        args = (arm, candidate, arm.side, self.output / "whole_task")
        if config is None:
            return WholePick(*args)
        from .timing_runtime import TimingWholePick

        return TimingWholePick(*args, config)

    def timing_pick(self, candidate):
        self.make_pick(candidate).run()
        self.harvester.task_completed = True

    def follow_short_straight(self, phase, target, previous, expected_joints):
        nav, arm = self.navigator, self.harvester
        if (nav.active_goal is not None or arm.parking_engaged or arm.transit_status is not True or
                any(abs(arm.joints[name]-value) > .02 for name, value in zip(JOINTS, expected_joints, strict=True))):
            raise RuntimeError("Short repark drive not authorized")
        armed = arm.wait_observation()["base_in_world"]
        angle = Rotation.from_quat(armed[3:]).as_euler("xyz")[2]
        start = [*armed[:2], float(angle)]
        yaw = target[2]
        direction = np.array([math.cos(yaw), math.sin(yaw)])
        normal = np.array([-direction[1], direction[0]])
        delta = np.asarray(target[:2])-start[:2]
        if (math.dist(armed[:2], previous[:2]) > .025 or not .16 <= delta@direction <= max(STEPS_M)+.02 or
                abs(delta@normal) > .014 or abs(math.remainder(angle-yaw, math.tau)) > .055):
            raise RuntimeError("Released base does not match the screened straight repark")
        info = self.manifest["mobile_research"]["map"]
        grid = Grid.read(Path(info["research_yaml"]))
        hull = footprint_rectangle(info["footprint"], pad=FOOTPRINT_PAD_M)
        blocked = blocked_segment(grid, [start, target], hull)
        if blocked is not None:
            raise RuntimeError("Short repark footprint sweeps an occupied or unknown cell")
        entry = dict(phase=phase, status="following", method="checked_short_straight",
                     feedback_source="direct Gazebo odometry and clock on bridge executor",
                     path=[start[:2], target[:2]], path_map_clear=True, requested_goals=[target])
        self.report["navigation"].append(entry)
        tag = "repark" if phase == "mobile_repark" else "active_observe"
        self.event(f"{tag}_short_drive_started", phase=phase, start=start, target=target, maximum_speed_mps=.10,
                   expected_transit_joints=expected_joints)
        counts = Counter()
        previous_ns = -1
        try:
            wall_start = time.monotonic()
            last_fresh = wall_start
            sample, clock_ns = self.bridge.sample()
            if clock_ns <= 0:
                raise RuntimeError("Short repark cannot begin without the Gazebo clock")
            opened_ns = max(clock_ns, sample.stamp_ns+1 if sample is not None else clock_ns)
            deadline = SimulationDeadline(15., clock_ns/1e9, wall_start)
            with self.bridge.short_drive() as steer:
                while True:
                    sample, clock_ns = self.bridge.sample()
                    wall = time.monotonic()
                    deadline.check(clock_ns/1e9, wall)
                    if self.manifest["mobile_research"].get("adaptive_stow"):
                        joints, hold = self.bridge.transit_feedback()
                        veto = transit_veto(joints, hold, wall, clock_ns, expected_joints)
                        if veto:
                            entry["transit_veto"] = dict(kind=veto, hold=None if hold is None else hold[0],
                                hold_age_sec=None if hold is None else wall-hold[1],
                                joint_age_sec=None if joints is None else wall-joints.received_at,
                                joint_stamp_sec=None if joints is None else joints.stamp_ns/1e9,
                                measured=None if joints is None else joints.positions, reference=expected_joints)
                            raise RuntimeError(f"Compact arm transit veto: {veto}")
                    if wall-last_fresh > .45:
                        raise TimeoutError("Short repark lost fresh, advancing simulation odometry")
                    if wall-wall_start > 22.:
                        raise TimeoutError("Short repark exceeded its wall-clock budget")
                    reason = feedback_veto(sample, clock_ns, wall, opened_ns, previous_ns)
                    if reason:
                        counts[reason] += 1
                        time.sleep(.01)
                        continue
                    previous_ns, last_fresh = sample.stamp_ns, wall
                    counts["accepted"] += 1
                    measured_yaw = Rotation.from_quat(sample.pose[3:]).as_euler("xyz")[2]
                    xy = list(sample.pose[:2])
                    command = short_drive_command(xy, measured_yaw, start, target)
                    if command is None:
                        self.bridge.permit(False)
                        entry.update(status="succeeded", termination="short_odometry_stop")
                        self.event(f"{tag}_short_drive_stop", phase=phase, xy=xy, yaw=measured_yaw,
                                   source_stamp_sec=sample.stamp_ns/1e9)
                        return
                    vx, wz = command
                    preview = [xy[0]+.10*math.cos(measured_yaw), xy[1]+.10*math.sin(measured_yaw), measured_yaw+.10*wz/vx]
                    if blocked_segment(grid, [[*xy, measured_yaw], preview], hull) is not None:
                        raise RuntimeError("Measured short repark left the reserved map clearance")
                    steer(vx, wz)
        except Exception as error:
            entry.update(status="failed", error=str(error))
            raise
        finally:
            entry.update(feedback_checks=dict(counts), last_accepted_stamp_ns=previous_ns)

    def follow_measured_egress(self, path, target, start, timeout):
        nav = self.navigator
        predictive = self.manifest["mobile_research"].get("predictive_egress_stop")
        nav.wait_ready()
        nav.wait_active("controller_server")
        if not nav.controller.wait_for_server(timeout_sec=10.):
            raise RuntimeError("Local MPPI action server unavailable")
        request = FollowPath.Goal(path=path, controller_id="FollowPath", goal_checker_id="goal_checker")
        terminal, progress = TerminalProgress(), PathProgress()

        def now():
            return nav.get_clock().now().nanoseconds/1e9

        def feedback(message):
            if nav.pose is None:
                return
            p = nav.pose.pose.pose.position
            remaining = float(message.feedback.distance_to_goal)
            clock = now()
            terminal.update(remaining, math.dist([p.x, p.y], target[:2]), clock)
            progress.update(remaining, clock)

        goal = nav.wait(nav.controller.send_goal_async(request, feedback_callback=feedback), 10.)
        if not goal.accepted:
            raise RuntimeError("Local MPPI rejected the cargo path")
        nav.active_goal = goal
        result = goal.get_result_async()
        opened = now()
        deadline = SimulationDeadline(timeout, opened, time.monotonic())
        self.bridge.permit(True)
        while not result.done():
            rclpy.spin_once(nav, timeout_sec=.05)
            clock, wall = now(), time.monotonic()
            msg = nav.pose
            if msg is not None and msg.header.frame_id == "map" and wall-nav.last_pose_receipt < .4:
                stamp = msg.header.stamp.sec+msg.header.stamp.nanosec/1e9
                p, q = msg.pose.pose.position, msg.pose.pose.orientation
                twist = [msg.twist.twist.linear.x, msg.twist.twist.angular.z]
                xy = [p.x, p.y]
                if max(opened, clock-.3) <= stamp <= clock+.05 and not result.done():
                    if all(map(math.isfinite, (q.x, q.y, q.z, q.w))) and math.hypot(q.x, q.y, q.z, q.w) > .99:
                        yaw = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_euler("xyz")[2]
                        terminal_stop = capture_egress(xy, yaw, twist, target, start)
                        braking = predictive and clock-stamp <= .12 and bounded_brake(xy, yaw, twist, target, start)
                        overshot = predictive and beyond_egress_limit(xy, target, start)
                        if terminal_stop or braking or overshot:
                            self.bridge.permit(False)
                            nav.wait(goal.cancel_goal_async(), 5.)
                            status = nav.wait(result, 5.).status
                            nav.active_goal = None
                            if status not in (GoalStatus.STATUS_CANCELED, GoalStatus.STATUS_SUCCEEDED):
                                raise RuntimeError(f"Local MPPI ended with action status={status} at the stop request")
                            if overshot and not (terminal_stop or braking):
                                self.event("egress_overshoot_veto", observed_xy=xy, observed_yaw=yaw,
                                           observed_twist=twist, source_stamp_sec=stamp)
                                raise RuntimeError("Measured cargo pose exceeded the terminal overshoot bound")
                            self.event("measured_egress_stop", observed_xy=xy, observed_yaw=yaw,
                                       observed_twist=twist, source_stamp_sec=stamp, native_status=status,
                                       stop_reason="bounded_brake" if braking else "already_slow")
                            return "bounded_brake" if braking else "measured_stop"
            if not result.done():
                if terminal.expired(clock) or progress.expired(clock):
                    raise RuntimeError("Path progress stalled before the measured cargo stop")
                deadline.check(clock, wall)
        nav.active_goal = None
        if result.result().status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError(f"MPPI path execution failed, action status={result.result().status}")
        return "native_goal"

    def follow_pose_curve(self, native, target, origin, timeout, entry):
        nav, arm = self.navigator, self.harvester
        if nav.active_goal is not None or arm.parking_engaged or arm.transit_status is not True:
            raise RuntimeError("Exclusive cargo controller is not authorized")
        start = [*origin[:2], float(Rotation.from_quat(origin[3:]).as_euler("xyz")[2])]
        radius = float(self.manifest["minimum_turning_radius_m"])
        curve = CargoCurve.from_poses(start, target, radius)
        reference = curve.samples()
        info = self.manifest["mobile_research"]["map"]
        grid = Grid.read(Path(info["research_yaml"]))
        hull = footprint_rectangle(info["footprint"], pad=FOOTPRINT_PAD_M)
        offset = float(corridor_distances(reference, native).max())
        if offset > CORRIDOR_M or blocked_segment(grid, reference, hull) is not None:
            raise RuntimeError("Cargo pose curve did not fit the screened native map corridor")
        entry.update(pose_curve_reference=reference, pose_curve_max_native_distance_m=offset,
                     pose_curve_radius_m=radius)
        self.event("cargo_pose_curve_registered", start=start, target=target,
                   maximum_native_distance_m=offset, minimum_turning_radius_m=radius)
        wall_start = last_fresh = time.monotonic()
        first, clock_ns = self.bridge.sample()
        if clock_ns <= 0:
            raise RuntimeError("Cargo pose control requires the current simulation clock")
        opened = max(clock_ns, first.stamp_ns+1 if first is not None else clock_ns)
        deadline = SimulationDeadline(timeout, clock_ns/1e9, wall_start)
        previous_ns, counts = -1, Counter()
        expected = STOW[:len(JOINTS)]

        def clearance(poses):
            native_offset = float(corridor_distances(poses, native).max())
            blocked_pose = blocked_segment(grid, poses, hull)
            return native_offset > CORRIDOR_M or blocked_pose is not None, native_offset, blocked_pose

        try:
            with self.bridge.short_drive() as steer:
                while True:
                    sample, clock_ns = self.bridge.sample()
                    wall = time.monotonic()
                    deadline.check(clock_ns/1e9, wall)
                    if wall-last_fresh > .45 or wall-wall_start > 65.:
                        raise TimeoutError("Cargo pose controller lost feedback or exhausted its wall budget")
                    joints, hold = self.bridge.transit_feedback()
                    veto = transit_veto(joints, hold, wall, clock_ns, expected)
                    if veto is not None:
                        raise RuntimeError(f"Cargo pose controller rejected transit: {veto}")
                    reason = feedback_veto(sample, clock_ns, wall, opened, previous_ns)
                    if reason is not None:
                        counts[reason] += 1
                        time.sleep(.008)
                        continue
                    previous_ns, last_fresh = sample.stamp_ns, wall
                    counts["accepted"] += 1
                    xy = sample.pose[:2]
                    yaw = float(Rotation.from_quat(sample.pose[3:]).as_euler("xyz")[2])
                    command = curve.command(xy, yaw, sample.twist)
                    stop_reason = "preferred_terminal" if command is None else None
                    if command is not None:
                        veto, future_offset, blocked_pose = clearance(preview_arc(xy, yaw, *command))
                        if veto:
                            if curve.can_stop(xy, yaw, sample.twist):
                                stop_reason = "brake_before_unchecked_forward_preview"
                            else:
                                self.event("cargo_pose_curve_preview_veto", observed_xy=xy, observed_yaw=yaw,
                                           native_distance_m=future_offset, first_blocked_pose=blocked_pose,
                                           source_stamp_sec=sample.stamp_ns/1e9)
                                raise RuntimeError("Cargo preview left the checked forward map corridor")
                    if stop_reason is not None:
                        # Stopping is also a swept-footprint motion, even when the next drive command would be illegal.
                        veto, _, _ = clearance(braking_arc(xy, yaw, *sample.twist))
                        self.bridge.permit(False)
                        if veto:
                            raise RuntimeError("Cargo braking envelope left the checked forward map corridor")
                        self.event("egress_pose_curve_stop", observed_xy=xy, observed_yaw=yaw, observed_twist=sample.twist,
                                   source_stamp_sec=sample.stamp_ns/1e9, stop_reason=stop_reason)
                        return "pose_curve_stop"
                    steer(*command)
        finally:
            entry.update(pose_curve_feedback=dict(counts), pose_curve_last_source_ns=previous_ns)

    def navigate(self, phase, points):
        """A short precision leg must not become an unbounded Dubins detour."""
        arm, nav = self.harvester, self.navigator
        start = arm.wait_observation()["base_in_world"]
        if arm.parking_engaged or arm.transit_status is not True or any(
                abs(arm.joints[name]-value) > .02 for name, value in zip(JOINTS, STOW)):
            raise RuntimeError("Mobile research navigation requires a stowed arm and released parking fixture")
        entry = dict(phase=phase, status="planning", requested_goals=points)
        self.report["navigation"].append(entry)
        self.event("planning", phase=phase, attempt=1)
        nav.begin_route(points)
        try:
            path = nav.plan(points)
            poses = []
            for stamped in path.poses:
                point, q = stamped.pose.position, stamped.pose.orientation
                yaw = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_euler("xyz")[2]
                poses.append([point.x, point.y, yaw])
            xy = [pose[:2] for pose in poses]
            length = sum(math.dist(a, b) for a, b in zip(xy, xy[1:]))
            direct = math.dist(start[:2], points[-1][:2])
            entry.update(path=xy, path_length_m=length, plan_endpoint=poses[-1])
            if length > 1.8*direct+.30:
                raise RuntimeError("The precision leg would require a long detour")
            if phase == "mobile_repark":
                heading = points[-1][2]
                forward = np.array([math.cos(heading), math.sin(heading)])
                lateral = np.array([-forward[1], forward[0]])
                relative = np.asarray(xy)-start[:2]
                if (len(poses) < 2 or length < .14 or np.any(abs(relative@lateral) > .045) or
                        np.any(np.diff(relative@forward) < -.005) or
                        any(abs(math.remainder(pose[2]-heading, math.tau)) > .20 for pose in poses) or
                        math.dist(poses[-1][:2], points[-1][:2]) > .035):
                    raise RuntimeError("Native path is not a short, forward-only repark")
            if self.manifest["mobile_research"]["verify_map_path"]:
                info = self.manifest["mobile_research"]["map"]
                blocked = blocked_segment(Grid.read(Path(info["research_yaml"])), poses, info["footprint"])
                entry.update(path_map_clear=blocked is None, first_blocked_pose=blocked)
                if blocked is not None:
                    raise RuntimeError("Native path sweeps an occupied or unknown cell on the private orchard map")
            entry["status"] = "following"
            self.event("following", phase=phase, path_length_m=length)
            maximum = self.manifest["mobile_research"]["parking_profile"]["FollowPath.vx_max"]
            timeout = max(40., 2.5*length/maximum)
            if phase == "mobile_with_cargo" and self.manifest["mobile_research"]["cargo_pose_curve"]:
                finish = self.follow_pose_curve(poses, points[-1], start, timeout, entry)
            elif phase == "mobile_with_cargo" and self.manifest["mobile_research"]["observed_egress"]:
                finish = self.follow_measured_egress(path, points[-1], start, timeout)
            else:
                self.bridge.permit(True)
                nav.follow(path, timeout=timeout)
                finish = "native_goal"
            entry.update(status="succeeded", termination=finish)
            self.event("navigation_completed", phase=phase)
        except Exception as error:
            entry.update(status="failed", error=str(error))
            self.event("navigation_attempt_failed", phase=phase, error=str(error))
            raise
        finally:
            self.bridge.permit(False)
            nav.stop()

    def arrived(self, name, target, previous, *, minimum_travel=TRAVEL_M, expected_joints=None):
        mobile = self.manifest["mobile_research"]
        if mobile.get("short_straight") and (name == "mobile_repark" or name.startswith("mobile_observe_")):
            self.follow_short_straight(name, target, previous, STOW[:len(JOINTS)] if expected_joints is None else expected_joints)
        else:
            self.navigate_profile(name, [target], "/controller_server", mobile["parking_profile"])
        self.wait_sim(1.)
        observed = self.harvester.wait_observation()["base_in_world"]
        if not np.isfinite(observed).all():
            raise RuntimeError(f"Nonfinite measured vehicle pose at {name}")
        yaw = Rotation.from_quat(observed[3:]).as_euler("xyz")[2]
        linear_error, angle_error = pose_error(observed[:2], yaw, target)
        driven = math.dist(previous[:2], observed[:2])
        self.event("mobile_leg_observed", phase=name, required_pose=target, actual_pose=observed,
                   travel_displacement_m=driven, position_error_m=linear_error, angle_error_rad=angle_error)
        if linear_error > POSITION_M or angle_error > HEADING_RAD or driven < minimum_travel:
            raise RuntimeError(f"The observed vehicle did not drive and settle at the {name} endpoint")
        self.wait_sim(1.)
        sample = self.harvester.wait_observation()
        settled = sample["base_in_world"]
        stationary_drift = math.dist(observed[:2], settled[:2])
        if stationary_drift > .015:
            raise RuntimeError(f"Base did not remain stationary at {name} with drive output disabled")
        if name == "mobile_with_cargo" and mobile.get("predictive_egress_stop"):
            final_yaw = Rotation.from_quat(settled[3:]).as_euler("xyz")[2]
            final_twist = [sample["base_speed"], sample["base_yaw_rate"]]
            if not capture_egress(settled[:2], final_yaw, final_twist, target, previous):
                raise RuntimeError("Measured cargo pose or speed after braking did not satisfy the terminal limits")
            self.event("egress_brake_settled", linear_speed=sample["base_speed"], yaw_rate=sample["base_yaw_rate"],
                       limits=[LINEAR_STOP_MPS, ANGULAR_STOP_RADPS])
        self.event("mobile_stationary_verified", phase=name, drift_m=stationary_drift)
        return settled

    def run_mobile(self):
        arm = self.harvester
        mobile = self.manifest["mobile_research"]
        activate_navigation(self.navigator, self.event)
        self.navigator.wait_ready(timeout=75.)
        origin = arm.wait_observation()["base_in_world"]
        if not np.isfinite(origin).all() or math.dist(origin[:2], mobile["start"][:2]) > .12:
            raise RuntimeError("Unexpected simulator start state")
        self.report.update(executed=True, status="mobile_driving", initial_observed_base=origin)
        arm.transit_hold(True)
        if mobile.get("observe_start"):
            self.wait_sim(1.)
            park = arm.wait_observation()["base_in_world"]
            self.event("mobile_observation_spawn", pose=park, configured_pose=mobile["park"], ingress_executed=False)
        else:
            park = self.arrived("mobile_to_pickup", mobile["park"], origin)
        if mobile.get("repark"):
            park = self.pick_with_repark(park)
        else:
            self.arm_test(7)
        self.report.update(status="mobile_harvest_verified", parked_observed_base=park)
        self.event("mobile_harvest_verified", harvested=self.report["harvested"])
        if mobile["exit"] is not None:
            arm.stow()
            final = self.arrived("mobile_with_cargo", mobile["exit"], park)
            sample = arm.wait_observation()
            model, = self.report["harvested"]
            fruit = next(item for item in sample["fruits"] if item["model"] == model)
            body = np.asarray(fruit["socket_in_world"])+Rotation.from_quat(fruit["orientation_in_world"]).apply([0, 0, -.032])
            center = world_to_base(body, sample["base_in_world"])
            x, y, z = center
            inside = bool(-.15 < x < .03 and abs(y) < .14 and .22 < z < .32)
            self.event("mobile_cargo_verified", model=model, center_in_tray_frame=center.tolist(), inside=inside,
                       final_observed_base=final)
            if not inside:
                raise RuntimeError("Fruit was lost during the simulated cargo leg")
            self.report.update(status="mobile_cargo_succeeded", final_observed_base=final)

    def pick_with_repark(self, initial_park):
        arm = self.harvester
        self.certified_transit = STOW[:len(JOINTS)]
        candidates = arm.candidates(maximum=1)
        if len(candidates) != 1:
            raise RuntimeError("The experiment needs exactly two registered physical fruit")
        self.report["observation_base"] = initial_park
        arm.parking_fixture(True)
        try:
            pick = self.make_pick(candidates[0])
            acquire = self.active_observation if self.manifest["mobile_research"].get("active_observe") else None
            pick.run(after_selection=self.repark_locked_target, acquire=acquire,
                     observation_envelope=dict(far_shoulder=VIEW_REACH_M, margin=VIEW_MARGIN_PX))
            arm.task_completed = True
            arm.stow()
            arm.transit_hold(True)
            arm.report["status"] = "repark_harvest_verified"
            self.report["harvested"] = arm.report["harvested"]
            return self.report["grasp_base"]
        finally:
            if arm.parking_engaged and not arm.report.get("held_fruit"):
                arm.parking_fixture(False)

    def active_observation(self, pick):
        from .active_views import HORIZON, MIN_MARGIN, OBSERVATION_REACH, certify, legal_successors, observation_features
        from .repark_planning import choose_transit_fold, screen_observation_drive
        from .view_q import Step, ViewValue

        arm = self.harvester
        mobile = self.manifest["mobile_research"]
        policy = mobile["active_observe"]
        weights = mobile.get("active_view_weights")
        fitted = ViewValue(Path(weights["path"]), weights["sha256"]) if weights is not None else None
        if not pick.visual_pair or pick.model is not None or not arm.parking_engaged or arm.transit_status is not True:
            raise RuntimeError("Active observation started after target selection or in motion")
        info = mobile["map"]
        grid = Grid.read(Path(info["research_yaml"]))
        library = None
        if mobile.get("adaptive_stow"):
            from parked_scene import MountedArm
            from .transit_stow_study import form_library

            library = form_library(MountedArm(ET.parse(arm.scenario.parent / "vehicle.urdf").getroot()))
        index, track = 0, None
        for attempt in range(HORIZON+1):
            filename = f"active_observation_{attempt:02d}.npz"
            frame, candidates, _, _, probability = pick.detect_visual_targets(filename, margin=MIN_MARGIN, far_shoulder=OBSERVATION_REACH)
            observed = arm.wait_observation()
            base = observed["base_in_world"]
            pair, track = certify(candidates, base, track)
            arm.event("active_view_observed", index=index, attempt=attempt, candidates=candidates, certified=pair is not None,
                      singleton_track=track, frame_stamp_ns=frame[2], measured_base=base, archive=filename)
            if pair is not None:
                pick.choices, pick.visual_pair_frame = pair, frame
                if mobile.get("transit_relative_selection"):
                    actual_joints = [arm.joints[j] for j in JOINTS]
                    if not arm.parking_engaged or arm.transit_status is not True or any(
                            abs(given-reference) > .02 for given, reference in zip(actual_joints, self.certified_transit, strict=True)):
                        raise RuntimeError("Cannot normalize selection against an unverified transit posture")
                    pick.selection_transit_reference = self.certified_transit[:]
                    arm.event("vla_selection_transit_reference", verified_joints=self.certified_transit,
                              measured_joints=actual_joints, scope="unselected input normalization only")
                os.link(pick.directory / filename, pick.directory / "visual_target_frame.npz")
                self.report["selection_base"] = base
                arm.event("paper_visual_pair_qualified", ordered_candidates=pair, frame_stamp_ns=frame[2],
                          order="first qualified mounted image left to right with any singleton track preserved")
                return
            if attempt == HORIZON:
                break
            yaw = float(Rotation.from_quat(base[3:]).as_euler("xyz")[2])
            start = [*base[:2], yaw]
            destinations = {}
            for i in legal_successors(index, (True,)*len(OBSERVATION_OFFSETS)):
                distance = OBSERVATION_OFFSETS[i]-OBSERVATION_OFFSETS[index]
                hull = footprint_rectangle(info["footprint"], pad=FOOTPRINT_PAD_M, egress=distance)
                if grid.covers_footprint(start, hull):
                    destinations[i] = displacement(start, distance)
            if not destinations:
                break
            legal = list(destinations)
            if fitted is not None:
                features = observation_features(frame[1][::2, ::2], probability, candidates)
                state = Step(index, "seek", track, features)
                scores = fitted.scores(state, HORIZON-attempt, legal).tolist()
                choice = legal[int(np.argmax(scores))]
            else:
                scores = None
                choice = (legal[0] if policy == "fixed_near" else
                          min(legal, key=lambda i: abs(OBSERVATION_OFFSETS[i]-.36)))
            target = destinations[choice]
            self.event("active_view_move_decision", policy=policy, old_index=index, new_index=choice, legal_indices=legal,
                       predicted_values=scores, target=target, remaining=HORIZON-attempt)
            if library is None:
                if not screen_observation_drive(arm, observed, target):
                    raise RuntimeError("Stowed arm did not clear the selected observation strip")
            else:
                if any(abs(arm.joints[j]-q) > .02 for j, q in zip(JOINTS, self.certified_transit, strict=True)):
                    raise RuntimeError("The last certified travel fold no longer matches the measured arm")
                selected = choose_transit_fold(arm, observed, target, library)
                if selected is None:
                    raise RuntimeError("No compact fold and parked transition passed the selected strip")
                name, joints, motion = selected
                if motion is not None:
                    arm.execute(motion)
                latest = arm.wait_observation()["base_in_world"]
                if math.dist(latest[:2], base[:2]) > .012 or any(
                        abs(arm.joints[j]-q) > .02 for j, q in zip(JOINTS, joints, strict=True)):
                    raise RuntimeError("Compact transit state was not realized without chassis movement")
                self.certified_transit = joints
                arm.event("compact_transit_measured", posture=name, joints=[arm.joints[j] for j in JOINTS], base=latest)
            arm.parking_fixture(False)
            self.arrived(f"mobile_observe_{attempt+1}", target, base,
                         minimum_travel=max(.13, .60*math.dist(base[:2], target[:2])),
                         expected_joints=self.certified_transit)
            arm.parking_fixture(True)
            index = choice
        raise RuntimeError("Active observation exhausted its safe moves without a verified pair")

    def repark_locked_target(self, pick):
        from task_vla_wire import OVERVIEW_FOV
        from task_vla_rollout import xyz
        from .fruit_target import FAR_SHOULDER_M, RADIAL_APPLE_M, bind
        from .repark_planning import screen_stations
        from .visual_tracks import actual_coordinates

        arm = self.harvester
        if not arm.parking_engaged or arm.transit_status is not True or not pick.visual_pair:
            raise RuntimeError("Repark requires a stationary, restrained arm and a locked visual pair")
        observation = arm.wait_observation()
        old = observation["base_in_world"]
        old_frame, chosen = pick.paper_chain.visual_lock
        anchor, = actual_coordinates([chosen], old)
        arm.event("repark_target_locked", model=pick.model, requested_side=pick.side, point_in_map=anchor,
                  pixel=chosen["uv"], base_in_world=old, frame_stamp_ns=old_frame[2])
        camera = [*arm.overview_pose[:3], *Rotation.from_euler("xyz", arm.overview_pose[3:]).as_quat()]
        shoulder = xyz(arm.fk(link="manipulator_link1").position)
        mobile = self.manifest["mobile_research"]
        info = mobile["map"]
        grid = Grid.read(Path(info["research_yaml"]))
        rows = proposals(old, anchor, camera, OVERVIEW_FOV, shoulder, grid, info["footprint"])
        if mobile.get("active_observe") and chosen["distance_to_shoulder_m"] <= FAR_SHOULDER_M:
            here = [*old[:2], float(Rotation.from_quat(old[3:]).as_euler("xyz")[2])]
            rows.insert(0, dict(target=here, predicted_base=old, travel_m=0., optically_plausible=True,
                                map_clear=grid.covers_footprint(here, footprint_rectangle(info["footprint"], FOOTPRINT_PAD_M))))
        self.event("repark_proposals", stations=rows, inputs="camera center, measured base, kinematics, private map")
        certificate = screen_stations(arm, observation, rows, pick.model, pick.paper_chain.scorer.angles)
        if certificate is None:
            raise RuntimeError("No visually plausible repark passed the fixed full-chain planning budget")
        park, angle = certificate
        self.event("repark_authorized", target=park, angle=angle, usage="station screen only; plans discarded")
        if park[:2] == old[:2]:
            actual = old
            self.event("repark_stationary_selected", pose=old, reason="observation station itself passed the complete arm screen")
        else:
            arm.parking_fixture(False)
            actual = self.arrived("mobile_repark", park, old, minimum_travel=max(.13, .60*math.dist(old[:2], park[:2])),
                                  expected_joints=self.certified_transit)
            arm.parking_fixture(True)
        self.report["grasp_base"] = actual
        frame, candidates, _, _, _ = pick.detect_visual_targets("visual_after_repark.npz")
        measured = arm.wait_observation()
        association = reacquire(anchor, candidates, measured["base_in_world"])
        arm.event("repark_visual_check", model=pick.model, anchor_in_map=anchor, candidates=candidates,
                  base_in_world=measured["base_in_world"], frame_stamp_ns=frame[2], associated=association is not None)
        if frame[2] <= old_frame[2] or association is None:
            raise RuntimeError("Could not uniquely reacquire the locked fruit after driving; arm stays stowed")
        selected, error = association
        centers = {}
        for fruit in measured["fruits"]:
            if fruit["model"] in pick.requested:
                body = np.asarray(fruit["socket_in_world"])+Rotation.from_quat(fruit["orientation_in_world"]).apply([0., 0., -RADIAL_APPLE_M])
                centers[fruit["model"]] = world_to_base(body, measured["base_in_world"])
        confirmed, binding_error = bind(selected, centers)
        if confirmed != pick.model:
            raise RuntimeError("Visual track changed its physical fruit identity; no substitution authorized")
        pick.paper_chain.visual_lock = frame, selected
        if pick.paper_chain.config.get("evidence_guided_retry"):
            pick.paper_chain.station_witness = confirmed, angle
            arm.event("settled_station_witness", model=confirmed, angle=angle,
                      scope="direction only, after fresh identity verification; no hypothetical trajectory")
        arm.event("repark_target_reacquired", model=confirmed, association_error_m=error,
                  binding_error_m=binding_error, new_pixel=selected["uv"], frame_stamp_ns=frame[2])
        arm.transit_hold(False)

    def run_parked(self):
        self.harvester.wait_observation()
        self.wait_sim(1.)
        self.report.update(executed=True, status="parked_research", scope="stationary arm trial; drive disabled")
        self.arm_test(7)
        self.harvester.stow()


def run(args):
    if (os.environ.get("ROS_LOCALHOST_ONLY"), os.environ.get("ROS_DOMAIN_ID")) != ("1", "96"):
        raise RuntimeError("Only the private loopback paper launcher may run this experiment")
    data = read(args.catalog)
    for path, digest in data["fingerprints"].items():
        if file_hash(Path(path)) != digest:
            raise ValueError(f"Orchard asset changed: {path}")
    planned_sites = {args.site, args.context_site} - {None}
    if planned_sites - {row["site"] for row in data["sites"]}:
        raise ValueError("Unknown native fruit site")
    args.output = args.output.resolve()
    with simulation_slot():
        args.output.mkdir(parents=True, exist_ok=False)
        scene = args.output / "scene"
        map_info, topics = prepare_mobile(data, args, scene)
        declared = map_info["declared_pose_free"]
        save(args.output / "map_preflight.json", map_info)
        if not all(declared.values()):
            problems = [role for role, accepted in declared.items() if not accepted]
            raise ValueError(f"Map preflight vetoed these poses: {problems}")
        if args.preflight_only:
            print(json.dumps(dict(status="map_preflight_only", declared_pose_free=declared)), flush=True)
            return
        os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
        rclpy.init(args=["--ros-args", "-r", "/fastlivo_rtk/ready:=/apple_rl/base/ready",
                         "-r", "/fastlivo_rtk/odometry:=/apple_rl/base/map_pose"])
        try:
            with ExitStack() as stack:
                policy = stack.enter_context(connect_vla(args.adapter.resolve(), args.output / "smolvla.log", whole_task=True))
                if (policy.metadata["view_schema"] not in STATE_DIMS or
                        (args.transit_relative_selection and policy.metadata["view_schema"] != RESEARCH_SCHEMA) or
                        (args.context_site is None and not policy.metadata.get("supports_annotated_target"))):
                    raise ValueError("The adapter does not support the declared task schema")
                start_stack(stack, scene, args.output, args.parked_only, nav_lifecycle=False, map_file=map_info["research_yaml"])
                if topics:
                    stack.enter_context(record_contacts(args.output / "base_contacts.jsonl", topics))
                trace = stack.enter_context((args.output / "nav_truth.jsonl").open("x", buffering=1))
                bridge = stack.enter_context(navigation_bridge(trace))
                if args.record_video:
                    stack.enter_context(record_video(args.output))
                mission = MobilePick(scene / "rdk", args.output, bridge, policy, 0., args.instruction_side or "left")
                mission.report["vla"] = policy.metadata
                try:
                    if args.parked_only:
                        mission.run_parked()
                    else:
                        mission.run_mobile()
                except Exception as error:
                    mission.report.update(status="failed", error=str(error))
                    mission.harvester.report.update(status="failed", error=str(error))
                    mission.harvester.event("failed", error=str(error))
                    raise
                finally:
                    mission.close()
                print(json.dumps(dict(status=mission.report["status"], harvested=mission.report["harvested"])), flush=True)
        finally:
            rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "chain", "adapter", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--site", required=True)
    parser.add_argument("--context-site", help="Second native fruit in a paired instruction trial")
    parser.add_argument("--instruction-side", choices=("left", "right"))
    parser.add_argument("--pair-anchor", type=Path, help="Reuse measured visual correspondence in a parked diagnostic")
    parser.add_argument("--parked-only", action="store_true", help="Instrument the arm task with no driving")
    parser.add_argument("--repark", action="store_true", help="Lock the requested fruit and physically drive to a verified grasp station")
    parser.add_argument("--short-straight", action="store_true", help="Use the checked local odometry controller for the short repark only")
    parser.add_argument("--active-observe", choices=("fixed_near", "fixed_reference", "learned"),
                        help="Try at most two short forward moves to find a usable pair before choosing fruit")
    parser.add_argument("--view-fit", type=Path, help="Sealed fitted-Q observation controller directory")
    parser.add_argument("--adaptive-stow", action="store_true", help="Test a collision-checked compact arm fold for observation moves")
    parser.add_argument("--transit-relative-selection", action="store_true", help="Normalize unselected feedback about the certified travel pose")
    parser.add_argument("--observe-start", action="store_true", help="Spawn at the first observation stop; still drive the repark leg")
    for name in ("start", "park", "exit"):
        parser.add_argument("--"+name, type=float, nargs=3, metavar=("X", "Y", "YAW"), required=name == "park")
    parser.add_argument("--budget", type=int, choices=range(1, 15), default=6)
    parser.add_argument("--full-map", type=Path, help="Uncropped source of the installed orchard map")
    parser.add_argument("--overview-first", action="store_true")
    parser.add_argument("--ik-priority", action="store_true")
    parser.add_argument("--tight-tracking", action="store_true", help="Use the experimental low-speed MPPI sampling profile")
    parser.add_argument("--record-contacts", action="store_true", help="Log sim chassis and wheel collision pairs")
    parser.add_argument("--wood-overlay", action="store_true", help="Add conservative source trunk collisions to the private map")
    parser.add_argument("--preflight-only", action="store_true", help="Save the research map and check stops without a simulator")
    parser.add_argument("--verify-map-path", action="store_true", help="Check swept footprints on the native Smac path before enabling drive")
    parser.add_argument("--observed-egress", action="store_true", help="Stop a cargo leg using fresh low-speed simulation odometry")
    parser.add_argument("--predictive-egress-stop", action="store_true", help="Test a braked cargo stop without weakening settled acceptance")
    parser.add_argument("--cargo-pose-curve", action="store_true", help="Track a screened forward pose curve on a local cargo leg")
    parser.add_argument("--pregrasp-retry", action="store_true", help="Reobserve a premature VLA close request before any new motion")
    parser.add_argument("--evidence-guided-retry", action="store_true", help="Reserve one recheck within the arm budget after a witnessed stow timeout")
    parser.add_argument("--visual-fit", type=Path, help="Qualify a chassis RGB-D target without using a projected simulator cue")
    parser.add_argument("--visual-variant", default="rgbd_counterfactual")
    parser.add_argument("--timing-variant", choices=("distance_rule", "progress_supervised"),
                        help="Opt-in simulated comparison for early or delayed gripper closing")
    parser.add_argument("--timing-head", type=Path, help="Sealed learned approach timing head")
    parser.add_argument("--diagnostic-overview-yaw", type=float,
                        help="Change only the virtual parked camera yaw and matching calibration")
    parser.add_argument("--record-video", action="store_true")
    args = parser.parse_args()
    if args.parked_only:
        if args.start is not None or args.exit is not None or args.observed_egress:
            parser.error("Stationary trials take only the park pose, no driving endpoints")
        args.start = args.park
    elif args.observe_start:
        if args.start is not None or not args.repark or (args.exit is not None and not valid_leg(args.park, args.exit)):
            parser.error("An observation-start trial needs --repark, no --start and a valid optional cargo exit")
        args.start = args.park
    elif args.start is None or not valid_leg(args.start, args.park) or (args.exit is not None and not valid_leg(args.park, args.exit)):
        parser.error("A mobile research leg must be finite with endpoints 1 to 8 metres apart")
    if args.observed_egress and (args.exit is None or not args.verify_map_path):
        parser.error("Measured egress requires an exit pose and native path verification")
    if args.predictive_egress_stop and not args.observed_egress:
        parser.error("Predicted braking is only available with measured egress enabled")
    if args.cargo_pose_curve and not (args.predictive_egress_stop and args.verify_map_path and args.wood_overlay):
        parser.error("The experimental cargo curve requires measured settling, native map and wood checks")
    if args.visual_fit is not None and not args.overview_first:
        parser.error("Visual target qualification requires synchronized chassis RGB-D")
    if ((args.timing_variant is not None and args.visual_fit is None) or
            (args.timing_variant == "progress_supervised") != (args.timing_head is not None)):
        parser.error("Timing comparisons need measured vision; only progress_supervised takes --timing-head")
    if args.diagnostic_overview_yaw is not None and (not args.parked_only or args.visual_fit is None or args.context_site is not None):
        parser.error("Camera yaw ablation is only available for a stopped, single-fruit vision experiment")
    if ((args.context_site is not None) != (args.instruction_side is not None) or args.context_site == args.site or
            (args.context_site is not None and args.visual_fit is None)):
        parser.error("A paired trial requires two different sites, a visual detector and one instruction side")
    if args.pair_anchor is not None and (args.context_site is None or not args.parked_only):
        parser.error("A recorded visual lock is currently only valid for a paired stationary follow-up")
    if args.repark and (args.parked_only or args.context_site is None or not args.verify_map_path or not args.wood_overlay):
        parser.error("Repark requires a paired visual trial, wood overlay, native path checks and enabled simulation drive")
    if args.short_straight and not args.repark:
        parser.error("The short straight control is only permitted in repark mode")
    if args.evidence_guided_retry and (not args.repark or args.budget < 2):
        parser.error("Evidence-guided retry requires a visually reacquired repark and at least two checks")
    if args.active_observe and not args.short_straight:
        parser.error("Active observation requires the checked short-leg controller")
    if (args.active_observe == "learned") != (args.view_fit is not None):
        parser.error("Only learned observation needs --view-fit")
    if args.adaptive_stow and not args.active_observe:
        parser.error("Adaptive stow is only available for movements during active observation")
    if args.transit_relative_selection and not args.adaptive_stow:
        parser.error("Transit-relative selection needs the checked adaptive stow research mode")
    run(args)


if __name__ == "__main__":
    main()
