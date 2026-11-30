"""Isolated two-stage RGB-D harvesting trial in the original Gazebo orchard."""

import argparse
from collections import deque
from contextlib import contextmanager, ExitStack
from itertools import product
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .vision import Camera, apples, reacquire, stem, track_stem
from experiments.apple_vision_rl import parked_scene
from experiments.apple_vision_rl.paper import orchard_physical_pick as fixture


OVERVIEW_FOV, WRIST_FOV = math.radians(100), math.radians(79)
OVERVIEW = ((.06, .18, .88, 0., .52, -.28), (.06, -.18, .88, 0., .52, -.95))
WRIST_MOUNT = np.array([-.064, 0., .031])
WRIST_AXIS = np.array([.004, 0., .145]) - WRIST_MOUNT
WRIST_AXIS /= np.linalg.norm(WRIST_AXIS)
_left = np.cross([-1., 0., 0.], WRIST_AXIS)
_left /= np.linalg.norm(_left)
WRIST_ROT = Rotation.from_matrix(np.column_stack((WRIST_AXIS, _left, np.cross(WRIST_AXIS, _left))))


class NoReachableFruit(RuntimeError):
    """Neither overview image contains another eligible fruit at this pose."""


class NoSafeVisualApproach(RuntimeError):
    """No verified wrist approach completed; the gripper has not closed."""


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def preview_pose(park):
    x, y, yaw = park
    origin = np.array([x, y, 0.])
    heading = Rotation.from_euler("z", yaw)
    eye = origin + heading.apply([-.53, .92, 1.24])
    target = origin + heading.apply([.19, -.06, .49])
    dx, dy, dz = target - eye
    return (*eye, 0., math.atan2(-dz, math.hypot(dx, dy)), math.atan2(dy, dx))


def configure_optics(engine, scene):
    path = scene / "world.sdf"
    doc = ET.parse(path)
    base = doc.find(".//model[@name='hil_ackermann']/link[@name='base_link']")
    base.remove(base.find("sensor[@name='apple_task_overview']"))
    for i, mount in enumerate(OVERVIEW):
        engine.mount_overview(base, mount, depth=True)
        sensor = base.find("sensor[@name='apple_task_overview']")
        sensor.set("name", f"orbot_overview_{i}")
        sensor.find("plugin").set("name", f"orbot_overview_plugin_{i}")
        sensor.find("plugin/camera_name").text = f"orbot_overview_{i}"
        sensor.find("plugin/frame_name").text = f"orbot_overview_{i}_optical"
        sensor.find("camera/horizontal_fov").text = str(OVERVIEW_FOV)
    wrist = doc.find(".//sensor[@name='apple_rl_wrist']")
    wrist.find("pose").text = " ".join(map(str, np.r_[WRIST_MOUNT, WRIST_ROT.as_euler("xyz")]))
    wrist.find("camera/horizontal_fov").text = str(WRIST_FOV)
    doc.write(path, encoding="utf-8")


def configure_finger_effort(scene, plugin, *, grip_damping=None):
    path = scene / "world.sdf"
    doc = ET.parse(path)
    vehicle = doc.find("world/model[@name='hil_ackermann']")
    servo = vehicle.find("plugin[@name='vehicle_manipulator_trajectory']/ros/remapping")
    if servo.text != "set_joint_trajectory:=/manipulator/joint_trajectory":
        raise ValueError("Unexpected simulation arm actuator topic")
    servo.text = "set_joint_trajectory:=/apple_rl/arm_pose"
    actuator = ET.SubElement(vehicle, "plugin", name="apple_research_finger_effort", filename=str(plugin))
    if grip_damping is not None:
        ET.SubElement(actuator, "extra_grip_damping_n_s_m").text = str(grip_damping)
    doc.write(path, encoding="utf-8")


def depth_image(message):
    if message.encoding != "32FC1":
        raise ValueError("Expected metric float32 depth")
    dtype = ">f4" if message.is_bigendian else "<f4"
    return np.frombuffer(message.data, dtype=dtype).reshape(message.height, message.step // 4)[:, :message.width]


def arm_class(engine, model):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from experiments.apple_vision_rl.paper.orchard_mobile_reserved_parking import fixed

    class Arm(fixture.teacher_class(engine, model)):
        parking_fixture = fixed
        plant = model
        tcp_in_shell = model.tcp

        def __init__(self, scene, out):
            super().__init__(scene, out, None, 0.)
            self.observation_cameras = [[deque(maxlen=12), deque(maxlen=12)] for _ in OVERVIEW]
            for i, queues in enumerate(self.observation_cameras):
                for queue, topic in zip(queues, ("image_raw", "depth/image_raw"), strict=True):
                    self.create_subscription(Image, f"/apple_rl/orbot_overview_{i}/{topic}",
                        lambda msg, q=queue: q.append((engine.nsec(msg.header.stamp), msg)), qos_profile_sensor_data)
            self.report.update(object_pose_source="calibrated live RGB-D only for motion",
                               fine_alignment="wrist RGB-D fruit/stem geometry")

        def read_overview(self, index):
            from experiments.apple_vision_rl.paper.continuous_orchard_live import image_array

            rgb_q, depth_q = self.observation_cameras[index]
            after = self.get_clock().now().nanoseconds
            until = time.monotonic() + 7
            while time.monotonic() < until:
                rclpy.spin_once(self, timeout_sec=.03)
                if not depth_q or depth_q[-1][0] <= after:
                    continue
                depth_t, depth = depth_q[-1]
                same = [msg for stamp, msg in rgb_q if stamp == depth_t]
                if same:
                    return image_array(same[-1]), depth_image(depth), depth_t
            raise TimeoutError(f"No aligned body RGB-D pair {index}")

    return Arm


def tool_pose(arm):
    p = arm.fk()
    return (np.array([p.position.x, p.position.y, p.position.z]),
            Rotation.from_quat([p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]))


def wrist_camera(arm, xyz, rotation):
    tcp = getattr(type(arm), "tcp_in_shell", parked_scene.TCP)
    return Camera(xyz + rotation.apply(WRIST_MOUNT - tcp), rotation * WRIST_ROT, WRIST_FOV)


def trace_grip(arm, trace, event, after, fruit=None, *, timeout=4):
    import rclpy

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if trace.is_file():
            for line in trace.read_text().splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (row["event"] == event and row["sim_s"] >= after and
                        (fruit is None or row["fruit"] == fruit)):
                    return row
        rclpy.spin_once(arm, timeout_sec=.03)
    raise TimeoutError(f"No physical {event} after the visual command")


def close_on_stem(arm, trace):
    from agribot_hil_apple.harvest import FINGERS

    now = arm.get_clock().now().nanoseconds / 1e9
    start = np.array([arm.joints[name] for name in FINGERS])
    slow_start = np.minimum(start, .0028)
    approach = np.linspace(start, slow_start, 30, endpoint=False)
    contact = np.linspace(slow_start, [.0009, .0009], 49)
    samples = np.vstack((approach, contact))
    delays = np.r_[np.full(len(samples) - 1, .02), 0.]
    arm.send_samples(FINGERS, samples, delays)
    grip = trace_grip(arm, trace, "established_grip", now, timeout=7.)

    measured = np.array([arm.joints[name] for name in FINGERS])
    # Stop the close ramp at contact. A small, fixed preload keeps each pad on
    # the stem without driving both fingers to the same no-load end stop.
    hold = np.maximum(measured - .00050, .0009)
    armed = arm.get_clock().now().nanoseconds / 1e9
    arm.send_samples(FINGERS, np.linspace(measured, hold, 7), np.r_[np.full(6, .02), 0.])
    arm.wait_joint_goal({}, .34)
    return grip, dict(jaws_m=hold.tolist(), measured_at_latch_m=measured.tolist(),
                      command_sim_s=armed, established_sim_s=arm.get_clock().now().nanoseconds / 1e9)


def grasp_frames(arm, chosen, up, *, wide=False, prior=None):
    from experiments.apple_vision_rl.paper.chain_oracle import frame_at_grasp

    shoulder = arm.fk(link="manipulator_link1").position
    shoulder = np.array([shoulder.x, shoulder.y, shoulder.z])
    approx = chosen.center + (chosen.radius + .021) * up
    views = ((0., 0.), (.28, 0.), (-.28, 0.), (.55, .1), (-.55, .1), (0., -.22))
    if wide:
        views += ((0., .24), (.35, .24), (-.35, .24), (.76, -.12), (-.76, -.12),
                  (.94, .12), (-.94, .12), (.40, -.28), (-.40, -.28))
    if prior is not None:
        views = (prior, *(view for view in views if view != prior))
    for azimuth, pitch in views:
        direction, q = frame_at_grasp(approx, shoulder, up, azimuth, pitch)
        yield approx - .100 * direction, direction, q


def carry_visual(arm, model, trace, offset, metrics):
    """Keep the gripping attitude; route around the shoulder if the direct path turns too far."""
    from experiments.apple_vision_rl.paper import orchard_min_turn_carry_probe as hold
    from experiments.apple_vision_rl.paper import orchard_orbit_carry_probe as orbit
    from experiments.apple_vision_rl.paper.orchard_cartesian_carry_probe import stage
    from agribot_hil_apple.harvest import JOINTS

    hold.verify_retained(trace, model)
    initial, attitude = tool_pose(arm)
    state = arm.state()
    q = np.array([arm.joints[name] for name in JOINTS])
    shoulder = arm.fk(link="manipulator_link1").position
    center = (shoulder.x, shoulder.y, shoulder.z)
    retime = fixture.retime

    def slow(*args, **kwargs):
        return retime(*args, **(kwargs | dict(speed=hold.CARRY_SPEED_M_S, rotation_rate=hold.CARRY_ROTATION_RAD_S)))

    # The front corners are inside the box and can be reached with less wrist rotation.
    slots = (*orbit.SLOTS, (.010, -.090, .36), (.010, .090, .36), (-.010, -.095, .36))
    yaws = (0., -.15, .15, -.28, .28, -.37, .37)
    for slot, yaw in product(slots, (0., -.28, .28, -.37, .37)):
        rotation = Rotation.from_rotvec([0., 0., yaw]) * attitude
        goal = np.asarray(slot) - rotation.apply(offset)
        try:
            # Give the native planner the branch predicted by the calibrated arm.
            seed = arm.plant.solve(goal, rotation, q)
            finger = [arm.joints[name] for name in parked_scene.FINGERS]
            joint_goal = arm.ik(goal, rotation.as_quat(), arm.state([*seed, *finger]))
            path = arm.plan(state, joint_goal)
            turn, excursion = hold.check_rotation(arm.plant, path, attitude)
        except (RuntimeError, TimeoutError):
            continue
        hold.verify_retained(trace, model)
        metrics["carry"] = dict(slot=slot, yaw=yaw, segments=1, turn=turn, excursion=excursion)
        with patch.object(fixture, "retime", slow):
            arm.execute(path)
        hold.verify_retained(trace, model)
        return
    options = []
    for slot, yaw in product(slots, yaws):
        end = np.asarray(slot) - (Rotation.from_rotvec([0., 0., yaw]) * attitude).apply(offset)
        try:
            arm.plant.solve(end, Rotation.from_rotvec([0., 0., yaw]) * attitude, q)
        except RuntimeError:
            continue
        layouts = [[(end, 1.)]] + [orbit.orbit(initial, end, center, r, z, direction)
                                  for r, z, direction in product((.14, .21, .27, .32), (0., .045), (-1, 1))]
        for points in layouts:
            try:
                travel = orbit.geometric(arm.plant, initial, q, attitude, points, yaw)
            except (ValueError, RuntimeError):
                continue
            options.append((float(travel.max()), float(travel.sum()), slot, yaw, points))
        if len(options) >= 24:
            break
    selected = None
    metrics["carry_candidates"] = dict(geometric=len(options), native_refusals=[])
    for _, _, slot, yaw, points in sorted(options, key=lambda row: row[:2])[:24]:
        hold.verify_retained(trace, model)
        try:
            _, witness, rotations = orbit.native(arm, arm.plant, state, q, attitude, points, yaw)
        except (ValueError, RuntimeError, TimeoutError) as error:
            metrics["carry_candidates"]["native_refusals"].append(str(error))
            continue
        selected = points, rotations
        metrics["carry"] = dict(slot=slot, yaw=yaw, segments=len(points), certificate=witness)
        break
    if selected is None:
        hold.verify_retained(trace, model)
        raise RuntimeError("No low-rotation, collision-checked visual carry path to tray")

    points, rotations = selected
    for (waypoint, _), rotation in zip(points, rotations, strict=True):
        hold.verify_retained(trace, model)
        path, _, _ = stage(arm, arm.plant, arm.state(), waypoint, rotation, attitude)
        with patch.object(fixture, "retime", slow):
            arm.execute(path)
    hold.verify_retained(trace, model)


def observe_fruit(arm, out, metrics, *, red_skin=False, selectable=None):
    shoulder = arm.fk(link="manipulator_link1").position
    shoulder = np.array([shoulder.x, shoulder.y, shoulder.z])
    detections = []
    for i, mount in enumerate(OVERVIEW):
        cam = Camera(np.asarray(mount[:3]), Rotation.from_euler("xyz", mount[3:]), OVERVIEW_FOV)
        rgb, depth, stamp = arm.read_overview(i)
        np.savez_compressed(out / f"overview_{i}.npz", rgb=rgb, depth_m=depth, stamp_ns=stamp,
                            camera_in_base=np.r_[cam.origin, cam.rotation.as_quat()], hfov=cam.hfov)
        for f in apples(rgb, depth, cam, red_skin=red_skin):
            if selectable is not None and not selectable(f.center):
                continue
            reach = np.linalg.norm(f.center - shoulder)
            if .13 < reach < .59 and f.center[2] > .24:
                detections.append((reach, i, f))
    detections.sort(key=lambda d: (d[0], d[2].residual))
    unique = []
    for entry in detections:
        if not any(np.linalg.norm(entry[2].center - old[2].center) < .027 for old in unique):
            unique.append(entry)
    detections = unique
    metrics["overview"] = [dict(camera=i, point=f.center.tolist(), radius=f.radius,
                                pixels=f.pixels, reach=float(reach)) for reach, i, f in detections]
    if not detections:
        raise NoReachableFruit("No reachable red apple in either chassis RGB-D view")
    metrics["phase"] = "body_rgbd_acquired"
    return detections


def visual_pick(arm, out, trace, up, metrics, *, observe_only, red_skin=False,
                selectable=None, custody=None, settle_finger_command=False, screen_loaded_transfer=False,
                forecast_before_closing=False, approach_seed=None, candidate_source=None, agent=None):
    import rclpy
    from agribot_hil_apple.harvest import FINGERS, JOINTS, STOW, pose
    from experiments.apple_vision_rl.paper.orchard_physical_pick import traction_displacement
    from experiments.apple_vision_rl.paper.full_orchard_collect import cargo_positions
    from experiments.apple_vision_rl.paper.continuous_orchard_live import stable_tray

    detections = (observe_fruit(arm, out, metrics, red_skin=red_skin, selectable=selectable)
                  if candidate_source is None else candidate_source())
    if observe_only:
        return

    chosen = None
    geometry = None

    def local_views():
        for number, (_, _, candidate) in enumerate(detections[:6]):
            for view_index, (approach, _, q) in enumerate(grasp_frames(arm, candidate, up)):
                yield number, view_index, candidate, approach, q, None

    views = local_views() if agent is None else agent.views(arm, detections, up, metrics, grasp_frames)
    for number, view_index, candidate, approach, q, path in views:
        if agent is None:
            try:
                if screen_loaded_transfer:
                    path = arm.take_ranked_pregrasp(approach, q)
                else:
                    start = arm.state()
                    seed = start
                    if approach_seed is not None and view_index == 0:
                        seed = arm.state([*approach_seed, *(arm.joints[name] for name in FINGERS)])
                    state = arm.ik(approach, q, seed)
                    path = arm.plan(start, state)
            except RuntimeError as e:
                metrics["last_pregrasp_refusal"] = str(e)
                continue
        if agent is not None:
            agent.feedback = "wrist_view_unusable"
            if path is None:
                arm.wait_observation()
            else:
                agent.check_start(arm, path)
        if path is not None:
            arm.execute(path)
        locked = None
        tracked_fruit = None
        for refinement in range(3):
            try:
                rgb, depth, stamp = arm.fresh_wrist()
            except TimeoutError:
                if agent is None:
                    raise
                agent.feedback = "wrist_stream_timeout"
                break
            xyz, rot = tool_pose(arm)
            cam = wrist_camera(arm, xyz, rot)
            np.savez_compressed(out / f"wrist_{number}_{len(metrics['wrist'])}.npz", rgb=rgb, depth_m=depth,
                                stamp_ns=stamp, camera_in_base=np.r_[cam.origin, cam.rotation.as_quat()], hfov=cam.hfov)
            reference = candidate.center if candidate_source is None or tracked_fruit is None else tracked_fruit.center
            max_error = .095 if candidate_source is not None and locked is None else .060
            visual = reacquire(apples(rgb, depth, cam, far=.45, red_skin=red_skin), reference, maximum=max_error)
            if agent is not None and visual is not None and not agent.matches_target(visual.center, metrics):
                visual = None
            # The body-camera fruit remains a search anchor if wrist RGB is dark or occluded.
            # Only live wrist depth can establish or continue the actual stem track.
            anchor_fruit = candidate if visual is None else visual
            if locked is not None:
                shape = track_stem(depth, cam, *locked)
            elif candidate_source is None or visual is not None:
                shape = stem(depth, cam, anchor_fruit, up)
            else:
                shape = None
            depth_available = bool(np.isfinite(depth).any()) if agent is not None else True
            metrics["wrist"].append(dict(camera_handoff=bool(visual), stem=bool(shape), stamp_ns=stamp,
                                          center=None if visual is None else visual.center.tolist(),
                                          nominal=candidate.center.tolist()))
            if agent is not None:
                metrics["wrist"][-1]["depth_available"] = depth_available
            if shape is None:
                if agent is not None:
                    agent.feedback = ("wrist_depth_unavailable" if not depth_available else
                                      "stem_not_visible" if visual is not None else "wrist_target_not_confirmed")
                break  # Try another checked view; require fresh evidence before closing.
            point, axis, support = shape
            metrics["wrist"][-1].update(target=point.tolist(), support=support, tracking=refinement > 0)
            if agent is not None and agent.mission:
                observed_fruit = anchor_fruit if tracked_fruit is None else tracked_fruit
                metrics["wrist"][-1].update(stem_axis=axis.tolist(), fitted_center=observed_fruit.center.tolist(),
                                            fitted_radius=observed_fruit.radius)
            if agent is not None and refinement == 0 and not agent.confirm_view(arm, metrics, q):
                break
            if locked is None:
                tracked_fruit = anchor_fruit
            locked = (point, axis)
            distance = np.linalg.norm(point - xyz)
            orientation = Rotation.from_quat(q)
            forward = orientation.apply([0., 0., 1.])
            lateral_error = np.linalg.norm((point - xyz) - ((point - xyz) @ forward) * forward)
            if refinement == 2 and distance <= .065 and lateral_error < .014:
                try:
                    if agent is not None and agent.mission:
                        path, point, axis, forecast = agent.plan_precise_grasp(
                            arm, metrics, tracked_fruit, point, axis, forward, q,
                            lambda target, stem_axis: track_stem(depth, cam, target, stem_axis), pose)
                        metrics["pre_close_transfer_forecast"] = forecast
                    else:
                        path = arm.cartesian(arm.state(), pose(point, q))
                    if (agent is None or not agent.mission) and (screen_loaded_transfer or forecast_before_closing):
                        metrics["pre_close_transfer_forecast"] = arm.forecast_transfer(
                            np.asarray(path.points[-1].positions), tracked_fruit.center, point, axis, forward)
                except RuntimeError as e:
                    metrics["last_final_refusal"] = str(e)
                    if agent is not None:
                        agent.feedback = "final_approach_refused"
                        metrics["wrist"][-1]["grasp_refusal"] = str(e)
                    break
                arm.execute(path)
                chosen, geometry = tracked_fruit, (axis, forward, q, point)
                break
            target = point - (.062 if refinement == 0 else .036) * forward
            try:
                path = arm.cartesian(arm.state(), pose(target, q))
            except RuntimeError as e:
                metrics["last_refinement_refusal"] = str(e)
                if agent is not None:
                    agent.feedback = "refinement_refused"
                break
            arm.execute(path)
        if chosen is not None:
            break

    if chosen is None and agent is not None and agent.skipped:
        arm.stow()
        metrics["phase"] = "agent_skipped"
        return
    if chosen is None:
        raise NoSafeVisualApproach("No motion with a fresh, collision-checked wrist stem estimate")
    metrics["phase"] = "wrist_alignment_complete"
    axis, direction, q, point = geometry
    contact_hold = bool(metrics.get("gripper", {}).get("extension_mm"))
    now = arm.get_clock().now().nanoseconds / 1e9
    try:
        if contact_hold:
            grip, metrics["grip_hold"] = close_on_stem(arm, trace)
        else:
            joints = [arm.joints[name] for name in JOINTS]
            ramp = np.linspace([*joints, *(arm.joints[n] for n in FINGERS)], [*joints, .0009, .0009], 41)
            arm.send_samples(JOINTS + FINGERS, ramp, np.r_[np.full(40, .02), 0.])
            grip = trace_grip(arm, trace, "established_grip", now)
    except TimeoutError:
        arm.fingers(.0089)
        raise
    metrics.update(phase="bilateral_grip", grip=grip)
    model = grip["fruit"]  # Event identity is only for custody verification after closing.
    if custody is not None:
        custody(model)
    if contact_hold:
        metrics["close_ramp_complete_sim_s"] = metrics["grip_hold"]["established_sim_s"]
    elif settle_finger_command:
        # The first bilateral contact can arrive before the complete close ramp.
        # Sending the next arm trajectory early would replace that unfinished command.
        remaining = now + .99 - arm.get_clock().now().nanoseconds / 1e9
        if remaining > 0.:
            arm.wait_joint_goal({}, remaining)
        metrics["close_ramp_complete_sim_s"] = arm.get_clock().now().nanoseconds / 1e9
    xyz, orientation = tool_pose(arm)
    grasp_offset = orientation.inv().apply(chosen.center - point)
    def twists(radians):
        return (Rotation.from_rotvec(axis * radians) * orientation).as_quat()

    motions = [("axial", xyz + traction_displacement(axis, direction, "axial"), q),
               ("bend", xyz + traction_displacement(axis, direction, "bend"), q),
               ("twist", xyz, twists(.30)), ("reverse_twist", xyz, twists(-.30))]
    if contact_hold:
        motions = motions[:1]
    metrics["detachment_attempts"] = []
    brk = None
    for mode, target, pull_q in motions:
        entry = dict(mode=mode)
        metrics["detachment_attempts"].append(entry)
        try:
            path = arm.cartesian(arm.state(), pose(target, pull_q))
        except RuntimeError as e:
            entry["planning_refusal"] = str(e)
            continue
        arm.execute(path)
        try:
            brk = trace_grip(arm, trace, "break", grip["sim_s"], model, timeout=.85)
            break
        except TimeoutError:
            entry["not_detached"] = True
    if brk is None:
        release_command = arm.get_clock().now().nanoseconds / 1e9
        arm.fingers(.0089)
        if custody is not None:
            trace_grip(arm, trace, "opened_grip", release_command, model)
            custody(None)
        raise RuntimeError(f"No verified detachment after {len(motions)} collision-checked stem motion(s)")
    if not brk["left"] or not brk["right"]:
        raise RuntimeError("Detachment occurred without bilateral contact")
    metrics.update(phase="physical_detach", detach=brk)
    xyz, current_orientation = tool_pose(arm)
    horizontal = direction - np.dot(direction, axis) * axis
    horizontal /= np.linalg.norm(horizontal)
    arm.execute(arm.cartesian(arm.state(), pose(xyz - .050 * horizontal - .030 * axis, current_orientation.as_quat())))
    carry_visual(arm, model, trace, grasp_offset, metrics)
    release_command = arm.get_clock().now().nanoseconds / 1e9
    metrics["release_command_sim_s"] = release_command
    arm.fingers(.0089)
    opened = trace_grip(arm, trace, "opened_grip", release_command, model)
    if custody is not None:
        custody(None)
    metrics.update(phase="released", release=opened)
    # Prepare stowing while the released fruit settles, then execute only
    # after the same independent tray observations pass.
    stow_plan = arm.plan(arm.state(), arm.state(STOW)) if contact_hold else None
    deadline = time.monotonic() + 14.
    samples = []
    while time.monotonic() < deadline:
        rclpy.spin_once(arm, timeout_sec=.05)
        if contact_hold:
            observation = arm.observation
            if (observation is None or time.monotonic() - arm.received > .25
                    or not np.isfinite([observation["stamp"], observation["base_speed"],
                                        observation["base_yaw_rate"]]).all()
                    or observation["base_speed"] > .035 or abs(observation["base_yaw_rate"]) > .05):
                samples.clear()
                continue
        else:
            observation = arm.wait_observation()
        stamp = observation["stamp"]
        sim_s = stamp if contact_hold else arm.get_clock().now().nanoseconds / 1e9
        if sim_s < opened["sim_s"] + 1. or (samples and
                (stamp <= samples[-1]["observation"] or sim_s - samples[-1]["sim_s"] < .16)):
            continue
        cargo, = cargo_positions(observation, [model])  # Scoring only, not a motion input.
        if candidate_source is not None:
            metrics["latest_tray_observation"] = cargo
        samples = [*samples, cargo | {"observation": stamp, "sim_s": sim_s}] if cargo["inside_tray"] else []
        if stable_tray(samples):
            metrics["tray"] = samples[-5:]
            if stow_plan is None:
                arm.stow()
            else:
                live = np.array([arm.joints[name] for name in JOINTS])
                if np.max(np.abs(live - stow_plan.points[0].positions)) > .003:
                    raise RuntimeError("The arm moved while the fruit was settling in the tray")
                arm.event("stowing_arm")
                arm.execute(stow_plan)
                arm.event("arm_stowed")
            final, = cargo_positions(arm.wait_observation(), [model])
            metrics["tray_after_stow"] = final
            if not final["inside_tray"]:
                raise RuntimeError("Fruit did not remain in the tray after the arm stowed")
            metrics["phase"] = "tray_and_stow_verified"
            return model
    raise RuntimeError("Fruit did not settle inside the actual tray")


def check_sim_scope():
    if ((os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("93", "1")
            or os.environ.get("ROS_DISCOVERY_SERVER")):
        raise RuntimeError("The OrBot trial can run only in its private, loopback-only software simulation")


def staged_layout(path, spec, rank):
    from experiments.apple_vision_rl.paper.catalog import file_hash

    layout = json.loads(path.read_text())
    source = path.parent
    if (layout.get("schema") != "orbot-same-tree-aisle-layout-v1" or
            layout["source_world_sha256"] != file_hash(spec["source"] / "world.sdf") or
            layout["world_sha256"] != file_hash(source / "world.sdf")):
        raise ValueError("Fruit layout no longer matches the original orchard or its audited copy")
    chosen, = [row for row in layout["rows"] if row["site"] == spec["site"]]
    if chosen["quality"] != "camera_and_approach":
        raise ValueError("This fruit has no staged parking configuration screened for approach")
    approaches = chosen["approach"]
    parks = [approaches["park"], *approaches.get("alternate_parks", [])]
    if not 0 <= rank < len(parks):
        raise ValueError(f"There are only {len(parks)} screened parking poses for this fruit")
    park = parks[rank]
    if len(park) != 3 or not np.isfinite(park).all():
        raise ValueError("Invalid staging pose")
    return source, park, "appearance" in layout, chosen


def layout_targets(world, mission, sites, wood_bounds):
    from experiments.apple_vision_rl.orchard_data import paper_targets, promote_fruit

    if len(sites) != 1 or not sites[0].startswith("background_"):
        return paper_targets(world, mission, sites, wood_bounds)
    site = sites[0]
    required = mission["orbot_background_stems_m"][site]
    stem_lengths = mission["fruit_socket_to_branch_m"]
    template = "harvest_apple_1"
    old = stem_lengths[template]
    try:
        stem_lengths[template] = required
        # Match the new visual stalk without altering the runtime perception contract.
        return promote_fruit(world, mission, [int(site.split("_")[1])], wood_bounds, training_stem=required)
    finally:
        stem_lengths[template] = old


def run(args, *, mobile=None, capture=None, policy=None, prelude=None, panorama=None, agent=None):
    check_sim_scope()
    import full_local as engine
    import gazebo_video
    import rclpy
    from experiments.apple_vision_rl.paper import collect
    from experiments.apple_vision_rl.paper import orchard_arm_clock_replay as arm_clock
    from experiments.apple_vision_rl.paper.full_orchard_collect import add_fixed_parking

    spec = fixture.witnessed_reference(args.reference, args.bench)
    if getattr(args, "reference_view", False):
        angles = tuple(spec["angles"])
        if not all(math.isfinite(v) for v in angles):
            raise ValueError("Invalid recorded approach angles")
        args.reference_angles = angles
    source, park, red_skin, station = (staged_layout(args.layout, spec, args.park_rank) if args.layout else
                                       (spec["source"], spec["park"], False, None))
    args.output.mkdir(parents=True, exist_ok=False)
    out = args.output
    scene, trace = out / "scene", out / "stem_trace.jsonl"
    if mobile is not None:
        if agent is not None and agent.mission:
            park = mobile.plan(source, park, spec["site"], station, out, agent=agent)
        else:
            park = mobile.plan(source, park, spec["site"], station, out)
    with (patch.object(engine, "camera_pose", preview_pose), patch.object(gazebo_video, "camera_pose", preview_pose),
          patch.object(engine, "paper_targets", layout_targets if args.layout else engine.paper_targets)):
        ready = engine.prepare(source, scene, True, park_pose=park, whole_task=True,
                               wood_cache=spec["wood"], paper_sites=[spec["site"]],
                               gui=args.gui, video=args.record_video)
    configure_optics(engine, scene)
    arm_model = parked_scene.MountedArm(ET.parse(scene / "vehicle.urdf").getroot())
    gripper_file = out / "gripper.json"
    gripper = json.loads(gripper_file.read_text()) if gripper_file.is_file() else None
    if gripper and gripper.get("extension_mm"):
        from experiments.apple_vision_rl.paper.catalog import file_hash

        builds = Path(__file__).resolve().parents[2] / ".local/apple_vision_rl/build"
        stem_plugin = builds / "contact_point_stem_jaws_damped/libapple_research_stem_break.so"
        damping = getattr(args, "finger_damping", None)
        finger_build = "finger_effort_grip_damped" if damping is not None else "finger_effort"
        finger_plugin = builds / finger_build / "libapple_research_finger_effort.so"
        for plugin in (stem_plugin, finger_plugin):
            if not plugin.is_file():
                raise FileNotFoundError(f"Build the research plugin at {plugin} first")
        if not np.allclose(arm_model.tcp, gripper["tcp_in_shell_m"]) or not np.allclose(arm_model.tcp[:2], 0.):
            raise ValueError("The simulated jaw and arm TCP calibration differ")
        fixture.mount_physics(scene, stem_plugin, trace, spec["grip_stiffness"],
                              tcp_z_m=float(arm_model.tcp[2]), contact_custody=True)
        configure_finger_effort(scene, finger_plugin, grip_damping=damping)
        if damping is not None:
            gripper["extra_grip_damping_n_s_m"] = damping
        gripper["stem_plugin_sha256"] = file_hash(stem_plugin)
        gripper["custody_model"] = "measured_stem_contact"
        gripper["finger_actuator_sha256"] = file_hash(finger_plugin)
        write_json(gripper_file, gripper)
    else:
        fixture.mount_physics(scene, spec["physics"], trace, spec["grip_stiffness"])
    add_fixed_parking(scene / "world.sdf", args.fixed_plugin)
    arm_clock.insert_clock(scene, arm_clock.clock_plugin())
    if mobile is not None:
        mobile.prepare_world(scene / "world.sdf")
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    metrics = dict(phase="startup", wrist=[], selectable_fruit_source="live RGB-D", physical_can=False,
                   optional_scene_layout=str(args.layout) if args.layout else None, staged_parking=park, red_skin=red_skin)
    if gripper:
        metrics["gripper"] = gripper
    if getattr(args, "reference_view", False):
        metrics["first_wrist_view_angles_rad"] = args.reference_angles
    try:
        with collect.simulation_slot(), ExitStack() as stack:
            rclpy.init(args=[])
            stack.callback(rclpy.try_shutdown)
            stack.enter_context(patch.object(arm_clock, "check_scope", check_sim_scope))
            stack.enter_context(arm_clock.patched_arm_clock(engine))
            viewer = None
            if args.gui:
                gazebo = engine.gazebo

                @contextmanager
                def desktop(*params, **kwargs):
                    nonlocal viewer
                    with gazebo(*params, **kwargs) as running, ExitStack() as windows:
                        viewer = engine.open_viewer(windows, out, running[1], 0.)
                        yield running

                stack.enter_context(patch.object(engine, "gazebo", desktop))
            fixture.bringup(engine, stack, scene, out)
            bridge = stack.enter_context(engine.navigation_bridge())
            bridge.permit(False)
            arm = arm_class(engine, arm_model)(scene / "rdk", out)
            stack.callback(arm.destroy_node)
            active, = ready["pickup_stops"][0]["target_models"]
            fixture.wait_event(arm, trace, "anchored", active)  # World fixture ready, not used by visual_pick.
            names = engine.JOINTS + engine.FINGERS
            until = time.monotonic() + 8.
            while not all(name in arm.joints for name in names):
                if time.monotonic() >= until:
                    raise TimeoutError("No initial arm feedback in the private simulation")
                rclpy.spin_once(arm, timeout_sec=.05)
            arm.wait_joint_goal(dict(zip(names, engine.STOW, strict=True)), .55)
            if panorama is not None:
                stack.enter_context(panorama.record(out))
            if mobile is not None:
                mobile.arrive(arm, bridge, scene / "world.sdf", metrics)
            base = arm.wait_observation()["base_in_world"]
            arm.parking_fixture(True)
            if mobile is not None:
                base = arm.wait_observation()["base_in_world"]
                mobile.verify_locked(base, metrics)
            arm.transit_hold(False)
            arm.environment({"base_in_world": base, "fruits": []})
            up = Rotation.from_quat(base[3:]).inv().apply([0., 0., 1.])
            with ExitStack() as video:
                model = prelude(arm, arm_model, active, scene, out, trace, metrics) if prelude else None
                if capture is not None:
                    recorder = video.enter_context(capture(out, spec["site"]))
                if args.record_video:
                    video.enter_context(gazebo_video.record_video(out))
                if viewer is not None and args.gui_preview_sec:
                    time.sleep(args.gui_preview_sec)
                if model is None and policy is None:
                    visual_recovery = getattr(args, "recover_if_policy_stops", False)
                    if panorama is not None:
                        metrics["selectable_fruit_source"] = "moving panoramic RGB and parked wrist RGB-D"
                    source = None if panorama is None else lambda: panorama.locate(
                        arm, out, metrics, base, for_agent=agent is not None)
                    pick_options = dict(observe_only=args.observe_only, red_skin=red_skin,
                                        selectable=mobile.selectable if mobile is not None else None,
                                        custody=mobile.custody if mobile is not None else None,
                                        settle_finger_command=capture is not None,
                                        forecast_before_closing=capture is not None or visual_recovery or panorama is not None,
                                        approach_seed=getattr(args, "approach_joints", None), candidate_source=source, agent=agent)
                    try:
                        model = visual_pick(arm, out, trace, up, metrics, **pick_options)
                    except (NoReachableFruit, NoSafeVisualApproach, TimeoutError) as error:
                        missed_grip = (str(error) == "No physical established_grip after the visual command"
                                       and metrics["phase"] == "wrist_alignment_complete")
                        if not visual_recovery or (isinstance(error, TimeoutError) and not missed_grip):
                            raise
                        metrics["visual_retry"] = {"reason": str(error), "restart_pose": "stow"}
                        for image in (*out.glob("wrist_*.npz"), *out.glob("overview_*.npz")):
                            image.rename(image.with_name(f"before_retry_{image.name}"))
                        metrics["wrist"] = []
                        arm.execute(arm.plan(arm.state(), arm.state(engine.STOW)))
                        model = visual_pick(arm, out, trace, up, metrics, **pick_options)
                elif policy is not None:
                    model = policy(arm, arm_model, active, scene, out, trace, metrics)
                if capture is not None:
                    if model != active:
                        raise RuntimeError(f"Expected {active} in the tray, observed {model}")
                    arm.transit_hold(True)
                    arm.wait_observation()
                    recorder.verified_hold = True
                    metrics["teacher_capture"] = {"site": spec["site"], "fruit": model}
                if args.record_video:
                    time.sleep(1.5)
            if mobile is not None:
                if agent is not None and agent.mission:
                    mobile.choose_departure(agent, metrics)
                expected = model if agent is not None else active
                mobile.depart(expected, model, metrics)
            if agent is not None and model is not None:
                agent.confirm_harvest(arm, metrics)
            write_json(arm.output, arm.report)
            if viewer is not None:
                write_json(out / "result.json", metrics)
                until = time.monotonic() + args.gui_hold_sec
                while time.monotonic() < until and viewer.poll() is None:
                    rclpy.spin_once(arm, timeout_sec=.2)
    except Exception as e:
        metrics["error"] = str(e)
        raise
    finally:
        write_json(out / "result.json", metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "bench", "fixed-plugin", "output"):
        parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--layout", type=lambda value: Path(value).resolve())
    parser.add_argument("--park-rank", type=int, default=0)
    parser.add_argument("--observe-only", action="store_true")
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--gui-preview-sec", type=float, default=0.)
    parser.add_argument("--gui-hold-sec", type=float, default=0.)
    args = parser.parse_args()
    if (not all(math.isfinite(v) and v >= 0. for v in (args.gui_preview_sec, args.gui_hold_sec)) or
            (args.gui_preview_sec or args.gui_hold_sec) and not args.gui):
        parser.error("Preview and hold durations require --gui and nonnegative finite seconds")
    if args.park_rank < 0 or args.park_rank and args.layout is None:
        parser.error("Parking ranks are nonnegative and require a layout")
    run(args)
