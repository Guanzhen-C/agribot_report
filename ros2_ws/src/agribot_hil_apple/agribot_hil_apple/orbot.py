"""Dual-stage RGB-D orchard harvesting with checked arm paths and contact evidence."""

from collections import deque
from itertools import product
import json
import math
import time
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import Image
from std_msgs.msg import Int64MultiArray, String

from .arm_preflight import approach_orientation
from .harvest import Harvester, FINGERS, JOINTS, pose, resample
from .orchard_rgbd import Camera, apples, reacquire, stem, track_stem
from .orchard_optics import CAMERAS, OVERVIEW, OVERVIEW_FOV, TCP, WRIST_MOUNT, WRIST_ROT, WRIST_FOV


MAX_WRIST_PATH_RAD = .85
MAX_TILT_FROM_CLOSE_RAD = .42
MAX_JOINT_PATH_RAD = np.pi
END_POSITION_M, END_ORIENTATION_RAD = .0025, .014
SLOTS = ((-.028, .082, .36), (-.052, .060, .36), (-.088, .08, .38), (-.060, -.060, .38))


class MountedArm:
    def __init__(self, urdf):
        joints = {joint.get("name"): joint for joint in urdf.findall("joint")}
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

    def pose(self, q, point=TCP):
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


def tcp_rates(joints, delays, fk):
    joints = np.asarray(joints, dtype=np.float64)
    delays = np.asarray(delays, dtype=np.float64)
    if (joints.ndim != 2 or joints.shape[1] != 6 or len(joints) < 2 or delays.shape != (len(joints),)
            or not np.isfinite(joints).all() or not np.isfinite(delays).all()
            or delays[-1] != 0. or np.any(delays[:-1] <= 0.)):
        raise ValueError("Expected an ordered six-joint path with positive sample intervals")
    points, rotations = zip(*(fk(row) for row in joints), strict=True)
    points = np.stack(points)
    if points.shape != (len(joints), 3) or not np.isfinite(points).all():
        raise ValueError("Expected an actual TCP position for each sampled arm state")
    rotation = Rotation.concatenate(rotations)
    return (float(np.max(np.linalg.norm(np.diff(points, axis=0), axis=1) / delays[:-1])),
            float(np.max((rotation[1:] * rotation[:-1].inv()).magnitude() / delays[:-1])))


def retime(trajectory, resample, fk, *, speed=.12, rotation_rate=.80, period=.020):
    if not (0. < speed <= .25 and 0. < rotation_rate <= 1.5 and 0. < period <= .020):
        raise ValueError("Invalid research demonstration speed limits")
    joints, delays, duration = resample(trajectory, period=period)
    before = tcp_rates(joints, delays, fk)
    factor = 1.
    rates = before
    for _ in range(5):
        ratio = max(rates[0]/speed, rates[1]/rotation_rate)
        if ratio <= 1. + 1.e-8:
            return joints, delays, duration, dict(scale=factor, unscaled_linear_m_s=before[0],
                   unscaled_angular_rad_s=before[1], linear_m_s=rates[0], angular_rad_s=rates[1])
        factor *= 1.04 * ratio
        # Sample the same MoveIt spline more densely in its original time, then dilate time.
        joints, original_delays, original_duration = resample(trajectory, period=period/factor)
        delays, duration = original_delays*factor, original_duration*factor
        rates = tcp_rates(joints, delays, fk)
    raise RuntimeError("The original arm trajectory could not be safely time-dilated")


def image_array(message):
    if message.encoding not in ("rgb8", "bgr8"):
        raise ValueError("Continuous actor accepts RGB camera images")
    img = np.frombuffer(message.data, dtype=np.uint8).reshape(message.height, message.step)
    img = img[:, :3*message.width].reshape(message.height, message.width, 3)
    return img if message.encoding == "rgb8" else img[:, :, ::-1]


def depth_image(message):
    if message.encoding != "32FC1":
        raise ValueError("Expected metric float32 depth")
    dtype = ">f4" if message.is_bigendian else "<f4"
    return np.frombuffer(message.data, dtype=dtype).reshape(message.height, message.step // 4)[:, :message.width]


def traction_displacement(axis, approach, mode):
    axis = np.asarray(axis, dtype=float)
    if axis.shape != (3,) or not np.isfinite(axis).all() or not .99 < np.linalg.norm(axis) < 1.01:
        raise ValueError("Use the original measured unit stem axis")
    if mode == "axial":
        # Preserve bilateral contact while the closed pads move along the stem.
        return -.0065 * axis
    if mode != "bend":
        raise ValueError("Unknown expert traction motion")
    tangent = approach - float(approach @ axis)*axis
    if np.linalg.norm(tangent) < 1.e-4:
        raise ValueError("The original approach cannot define a lateral bending motion")
    return -.008 * tangent / np.linalg.norm(tangent)


def check_rotation(plant, trajectory, reference):
    poses = [plant.pose(p.positions)[1] for p in trajectory.points]
    if len(poses) < 2:
        raise RuntimeError("Native carry planning returned no movement")
    travel = sum(float((b*a.inv()).magnitude()) for a,b in zip(poses, poses[1:]))
    maximum = max(float((x*reference.inv()).magnitude()) for x in poses)
    if travel > MAX_WRIST_PATH_RAD or maximum > MAX_TILT_FROM_CLOSE_RAD:
        raise RuntimeError(f"Native path turns the loaded wrist too far: {travel:.3f}, {maximum:.3f} rad")
    return travel, maximum


def stage(arm, plant, state, waypoint, rotation, initial_attitude):
    motion = arm.cartesian(state, pose(waypoint, rotation.as_quat()))
    if list(motion.joint_names) != JOINTS or len(motion.points) < 2:
        raise RuntimeError("Unusable mounted-arm Cartesian path")
    endpoint = motion.points[-1].positions
    p, q = plant.pose(endpoint)
    miss = float(np.linalg.norm(p-waypoint))
    error = float((q*rotation.inv()).magnitude())
    if miss > END_POSITION_M or error > END_ORIENTATION_RAD:
        raise RuntimeError(f"Cartesian endpoint not reached: {miss:.4f} m, {error:.3f} rad")
    turn, excursion = check_rotation(plant, motion, initial_attitude)
    next_joints = list(endpoint)+[state.joint_state.position[state.joint_state.name.index(j)] for j in FINGERS]
    return motion, arm.state(next_joints), dict(turn_rad=turn, excursion_rad=excursion, position_error_m=miss,
                                               orientation_error_rad=error, native_points=len(motion.points))


def orbit(start, end, shoulder, radius, uplift, direction):
    shoulder = np.asarray(shoulder)
    a, b = start[:2]-shoulder[:2], end[:2]-shoulder[:2]
    heading = float(np.arctan2(a[1], a[0]))
    delta = float(np.arctan2(b[1], b[0]))-heading
    delta = delta % (2*np.pi) if direction > 0 else -((-delta) % (2*np.pi))
    count = max(4, int(np.ceil(abs(delta)/.43)))
    points = []
    for idx, t in enumerate(np.linspace(0., 1., count+1)):
        h = heading+t*delta
        z = (1.-t)*start[2]+t*end[2]+uplift*np.sin(np.pi*t)
        points.append((np.r_[shoulder[:2]+radius*np.array([np.cos(h), np.sin(h)]), z],
                       (idx+1)/(count+2)))
    points.append((end, 1.))
    return points


def geometric(plant, initial_position, initial, attitude, points, delta):
    q, source, phase = initial.copy(), initial_position, 0.
    travel = np.zeros(len(q))
    for destination, goal_phase in points:
        count = max(1, int(np.ceil(np.linalg.norm(destination-source)/.027)))
        for t in np.linspace(0., 1., count+1)[1:]:
            rot = Rotation.from_rotvec([0., 0., ((1.-t)*phase+t*goal_phase)*delta])*attitude
            solved = plant.solve((1.-t)*source+t*destination, rot, q)
            step = np.abs(solved-q)
            if np.max(step) > .34:
                raise RuntimeError("The geometric path jumps to another arm branch")
            travel += step
            if np.max(travel) > MAX_JOINT_PATH_RAD:
                raise RuntimeError("The path winds a loaded joint too far")
            q = solved
        source, phase = destination, goal_phase
    return travel


def native(arm, plant, state, initial, attitude, points, delta):
    previous = initial.copy()
    total = np.zeros(len(initial))
    receipts, rotations = [], []
    for waypoint, phase in points:
        target = Rotation.from_rotvec([0., 0., phase*delta])*attitude
        path, state, details = stage(arm, plant, state, waypoint, target, attitude)
        knots = np.asarray([previous, *(p.positions for p in path.points)])
        total += np.abs(np.diff(knots, axis=0)).sum(axis=0)
        previous = knots[-1]
        if np.max(total) > MAX_JOINT_PATH_RAD or sum(row["turn_rad"] for row in receipts) + details["turn_rad"] > MAX_WRIST_PATH_RAD:
            raise RuntimeError("Full native path exceeds carried joint or wrist travel")
        receipts.append(details)
        rotations.append(target)
    return total, receipts, rotations


def frame_at_grasp(target, shoulder, stem, azimuth, elevation):
    horizontal = target - shoulder
    horizontal -= float(horizontal @ stem) * stem
    horizontal /= np.linalg.norm(horizontal)
    cross = Rotation.from_rotvec(stem * azimuth).apply(horizontal)
    direction = math.cos(elevation) * cross + math.sin(elevation) * stem
    return direction, approach_orientation(target, target - direction, stem)


def tool_pose(arm):
    p = arm.fk()
    return (np.array([p.position.x, p.position.y, p.position.z]),
            Rotation.from_quat([p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w]))


def grasp_frames(arm, chosen, up):
    shoulder = arm.fk(link="manipulator_link1").position
    shoulder = np.array([shoulder.x, shoulder.y, shoulder.z])
    approx = chosen.center + (chosen.radius + .021) * up
    for azimuth, pitch in ((0., 0.), (.28, 0.), (-.28, 0.), (.55, .1), (-.55, .1), (0., -.22)):
        direction, q = frame_at_grasp(approx, shoulder, up, azimuth, pitch)
        yield approx - .100 * direction, direction, q


def carry_visual(arm, model, offset, metrics):
    """Keep the gripping attitude; route around the shoulder if the direct path turns too far."""

    arm.verify_retained(model)
    initial, attitude = tool_pose(arm)
    state = arm.state()
    q = np.array([arm.joints[name] for name in JOINTS])
    shoulder = arm.fk(link="manipulator_link1").position
    center = (shoulder.x, shoulder.y, shoulder.z)
    # The front corners are inside the box and can be reached with less wrist rotation.
    slots = (*SLOTS, (.010, -.090, .36), (.010, .090, .36), (-.010, -.095, .36))
    previous_slots = getattr(arm, "manual_drop_slots", ())
    if previous_slots:
        slots = sorted(slots, key=lambda slot: -min(math.dist(slot[:2], old[:2]) for old in previous_slots))
    yaws = (0., -.15, .15, -.28, .28, -.37, .37)
    for slot, yaw in product(slots, (0., -.28, .28, -.37, .37)):
        rotation = Rotation.from_rotvec([0., 0., yaw]) * attitude
        goal = np.asarray(slot) - rotation.apply(offset)
        try:
            # Give the native planner the branch predicted by the calibrated arm.
            seed = arm.plant.solve(goal, rotation, q)
            finger = [arm.joints[name] for name in FINGERS]
            joint_goal = arm.ik(goal, rotation.as_quat(), arm.state([*seed, *finger]))
            path = arm.plan(state, joint_goal)
            turn, excursion = check_rotation(arm.plant, path, attitude)
        except (RuntimeError, TimeoutError):
            continue
        arm.verify_retained(model)
        metrics["carry"] = dict(slot=slot, yaw=yaw, segments=1, turn=turn, excursion=excursion)
        arm.execute(path, carried=True)
        arm.verify_retained(model)
        return
    options = []
    for slot, yaw in product(slots, yaws):
        end = np.asarray(slot) - (Rotation.from_rotvec([0., 0., yaw]) * attitude).apply(offset)
        try:
            arm.plant.solve(end, Rotation.from_rotvec([0., 0., yaw]) * attitude, q)
        except RuntimeError:
            continue
        layouts = [[(end, 1.)]] + [orbit(initial, end, center, r, z, direction)
                                  for r, z, direction in product((.14, .21, .27, .32), (0., .045), (-1, 1))]
        for points in layouts:
            try:
                travel = geometric(arm.plant, initial, q, attitude, points, yaw)
            except (ValueError, RuntimeError):
                continue
            options.append((float(travel.max()), float(travel.sum()), slot, yaw, points))
        if len(options) >= 24:
            break
    selected = None
    metrics["carry_candidates"] = dict(geometric=len(options), native_refusals=[])
    for _, _, slot, yaw, points in sorted(options, key=lambda row: row[:2])[:24]:
        arm.verify_retained(model)
        try:
            _, witness, rotations = native(arm, arm.plant, state, q, attitude, points, yaw)
        except (ValueError, RuntimeError, TimeoutError) as error:
            metrics["carry_candidates"]["native_refusals"].append(str(error))
            continue
        selected = points, rotations
        metrics["carry"] = dict(slot=slot, yaw=yaw, segments=len(points), certificate=witness)
        break
    if selected is None:
        arm.verify_retained(model)
        raise RuntimeError("No low-rotation, collision-checked visual carry path to tray")

    points, rotations = selected
    for (waypoint, _), rotation in zip(points, rotations, strict=True):
        arm.verify_retained(model)
        path, _, _ = stage(arm, arm.plant, arm.state(), waypoint, rotation, attitude)
        arm.execute(path, carried=True)
    arm.verify_retained(model)


def cargo_positions(obs, models):
    rotation = Rotation.from_quat(obs["base_in_world"][3:]).inv()
    origin = np.asarray(obs["base_in_world"][:3])
    fruits = {r["model"]:r for r in obs["fruits"]}
    cargo = []
    for model in models:
        if model not in fruits:
            cargo.append(dict(model=model, center_in_base=None, inside_tray=False))
            continue
        fruit = fruits[model]
        center = np.asarray(fruit["socket_in_world"])+Rotation.from_quat(fruit["orientation_in_world"]).apply([0.,0.,-.032])
        x,y,z = map(float,rotation.apply(center-origin))
        cargo.append(dict(model=model,center_in_base=[x,y,z],inside_tray=-.15<x<.03 and abs(y)<.14 and .22<z<.32))
    return cargo


def stable_tray(positions):
    return len(positions) >= 5 and max(math.dist(row["center_in_base"], positions[-1]["center_in_base"])
                                    for row in positions[-5:]) < .010


def in_robot_tray(center):
    x, y, z = center
    return -.17 < x < .05 and abs(y) < .16 and .19 < z < .34


def visual_pick(arm, out, up, metrics, *, observe_only, red_skin=False):

    shoulder = arm.fk(link="manipulator_link1").position
    shoulder = np.array([shoulder.x, shoulder.y, shoulder.z])
    detections = []
    for i, mount in enumerate(OVERVIEW):
        cam = Camera(np.asarray(mount[:3]), Rotation.from_euler("xyz", mount[3:]), OVERVIEW_FOV)
        rgb, depth, stamp = arm.read_overview(i)
        np.savez_compressed(out / f"overview_{i}.npz", rgb=rgb, depth_m=depth, stamp_ns=stamp,
                            camera_in_base=np.r_[cam.origin, cam.rotation.as_quat()], hfov=cam.hfov)
        for f in apples(rgb, depth, cam, red_skin=red_skin):
            reach = np.linalg.norm(f.center - shoulder)
            if getattr(arm, "manual_orchard", False) and in_robot_tray(f.center):
                continue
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
        raise RuntimeError("No reachable red apple in either chassis RGB-D view")
    metrics["phase"] = "body_rgbd_acquired"
    if observe_only:
        return

    chosen = None
    geometry = None
    for number, (_, i, candidate) in enumerate(detections[:6]):
        if chosen is not None:
            break
        for approach, direction, q in grasp_frames(arm, candidate, up):
            try:
                state = arm.ik(approach, q, arm.state())
                path = arm.plan(arm.state(), state)
            except RuntimeError as e:
                metrics["last_pregrasp_refusal"] = str(e)
                continue
            arm.execute(path)
            locked = None
            tracked_fruit = None
            for refinement in range(3):
                rgb, depth, stamp = arm.fresh_wrist()
                xyz, rot = tool_pose(arm)
                cam = Camera(xyz + rot.apply(WRIST_MOUNT - TCP), rot * WRIST_ROT, WRIST_FOV)
                np.savez_compressed(out / f"wrist_{number}_{len(metrics['wrist'])}.npz", rgb=rgb, depth_m=depth,
                                    stamp_ns=stamp, camera_in_base=np.r_[cam.origin, cam.rotation.as_quat()], hfov=cam.hfov)
                visual = reacquire(apples(rgb, depth, cam, far=.45, red_skin=red_skin), candidate.center)
                # The body-camera fruit remains a search anchor if wrist RGB is dark or occluded.
                # Only live wrist depth can establish or continue the actual stem track.
                anchor_fruit = candidate if visual is None else visual
                shape = stem(depth, cam, anchor_fruit, up) if locked is None else None
                if locked is not None:
                    shape = track_stem(depth, cam, *locked)
                metrics["wrist"].append(dict(camera_handoff=bool(visual), stem=bool(shape), stamp_ns=stamp,
                                              center=None if visual is None else visual.center.tolist(),
                                              nominal=candidate.center.tolist()))
                if shape is None:
                    break  # Try another checked view; never close without fresh evidence.
                point, axis, support = shape
                if locked is None:
                    tracked_fruit = anchor_fruit
                locked = (point, axis)
                metrics["wrist"][-1].update(target=point.tolist(), support=support, tracking=refinement > 0)
                distance = np.linalg.norm(point - xyz)
                orientation = Rotation.from_quat(q)
                forward = orientation.apply([0., 0., 1.])
                lateral_error = np.linalg.norm((point - xyz) - ((point - xyz) @ forward) * forward)
                if refinement == 2 and distance <= .065 and lateral_error < .014:
                    try:
                        path = arm.cartesian(arm.state(), pose(point, q))
                    except RuntimeError as e:
                        metrics["last_final_refusal"] = str(e)
                        break
                    arm.execute(path)
                    chosen, geometry = tracked_fruit, (axis, forward, q, point)
                    break
                target = point - (.062 if refinement == 0 else .036) * forward
                try:
                    path = arm.cartesian(arm.state(), pose(target, q))
                except RuntimeError as e:
                    metrics["last_refinement_refusal"] = str(e)
                    break
                arm.execute(path)
            if chosen is not None:
                break
    if chosen is None:
        raise RuntimeError("No motion with a fresh, collision-checked wrist stem estimate")
    metrics["phase"] = "wrist_alignment_complete"
    axis, direction, q, point = geometry
    now = arm.get_clock().now().nanoseconds / 1e9
    joints = [arm.joints[name] for name in JOINTS]
    ramp = np.linspace([*joints, *(arm.joints[n] for n in FINGERS)], [*joints, .0009, .0009], 41)
    arm.send_samples(JOINTS + FINGERS, ramp, np.r_[np.full(40, .02), 0.])
    try:
        grip = arm.trace_grip("established_grip", now)
    except TimeoutError:
        arm.fingers(.0089)
        raise
    metrics.update(phase="bilateral_grip", grip=grip)
    model = grip["fruit"]  # Event identity is only for custody verification after closing.
    arm.report["held_fruit"] = model
    arm.event("stem_contacts_confirmed", model=model, source="dual_finger_contact_plugin")
    xyz, orientation = tool_pose(arm)
    grasp_offset = orientation.inv().apply(chosen.center - point)
    def twists(radians):
        return (Rotation.from_rotvec(axis * radians) * orientation).as_quat()

    motions = [("axial", xyz + traction_displacement(axis, direction, "axial"), q),
               ("bend", xyz + traction_displacement(axis, direction, "bend"), q),
               ("twist", xyz, twists(.30)), ("reverse_twist", xyz, twists(-.30))]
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
            brk = arm.trace_grip("break", grip["sim_s"], model, timeout=.85)
            break
        except TimeoutError:
            entry["not_detached"] = True
    if brk is None:
        release_command = arm.get_clock().now().nanoseconds / 1e9
        arm.fingers(.0089)
        if getattr(arm, "manual_orchard", False):
            arm.trace_grip("opened_grip", release_command, model)
            arm.report.pop("held_fruit", None)
        raise RuntimeError("No verified detachment after four collision-checked stem motions")
    if not brk["left"] or not brk["right"]:
        raise RuntimeError("Detachment occurred without bilateral contact")
    metrics.update(phase="physical_detach", detach=brk)
    arm.event("stem_detached_from_tree", model=model, evidence=brk)
    xyz, current_orientation = tool_pose(arm)
    horizontal = direction - np.dot(direction, axis) * axis
    horizontal /= np.linalg.norm(horizontal)
    arm.execute(arm.cartesian(arm.state(), pose(xyz - .050 * horizontal - .030 * axis, current_orientation.as_quat())))
    carry_visual(arm, model, grasp_offset, metrics)
    release_command = arm.get_clock().now().nanoseconds / 1e9
    metrics["release_command_sim_s"] = release_command
    arm.fingers(.0089)
    opened = arm.trace_grip("opened_grip", release_command, model)
    if getattr(arm, "manual_orchard", False):
        arm.report.pop("held_fruit", None)
    metrics.update(phase="released", release=opened)
    deadline = time.monotonic() + 14.
    samples = []
    while time.monotonic() < deadline:
        rclpy.spin_once(arm, timeout_sec=.05)
        observation = arm.wait_observation()
        stamp = observation["stamp"]
        sim_s = arm.get_clock().now().nanoseconds / 1e9
        if sim_s < opened["sim_s"] + 1. or (samples and
                (stamp <= samples[-1]["observation"] or sim_s - samples[-1]["sim_s"] < .16)):
            continue
        cargo, = cargo_positions(observation, [model])  # Scoring only, not a motion input.
        samples = [*samples, cargo | {"observation": stamp, "sim_s": sim_s}] if cargo["inside_tray"] else []
        if stable_tray(samples):
            metrics["tray"] = samples[-5:]
            arm.stow()
            final, = cargo_positions(arm.wait_observation(), [model])
            metrics["tray_after_stow"] = final
            if not final["inside_tray"]:
                raise RuntimeError("Fruit did not remain in the tray after the arm stowed")
            metrics["phase"] = "tray_and_stow_verified"
            return model
    raise RuntimeError("Fruit did not settle inside the actual tray")


def stamp_ns(message):
    t = message.header.stamp
    return t.sec * 1_000_000_000 + t.nanosec


def latest_pair(rgb, depth, after, skew_ns):
    for stamp, image in reversed(depth):
        if stamp <= after:
            continue
        close = [(abs(t - stamp), -t, frame) for t, frame in rgb
                 if t > after and abs(t - stamp) <= skew_ns]
        if close:
            return min(close, key=lambda row: row[:2])[2], image, stamp
    return None


class OrBotHarvester(Harvester):
    def __init__(self, scenario, output, *, remote_cameras=False, manual_orchard=False):
        super().__init__(scenario, output)
        self.plant = MountedArm(ET.parse(scenario.parent / "vehicle.urdf").getroot())
        self.remote_cameras = remote_cameras
        self.manual_orchard = manual_orchard
        self.manual_drop_slots = []
        self.request = self.create_publisher(Int64MultiArray, "/hil/orbot/camera_request", 4)
        self.events = deque(maxlen=2048)
        self.create_subscription(String, "/hil/orbot/stem_event",
                                 lambda msg: self.events.append(json.loads(msg.data)), 100)
        self.frames = [(deque(maxlen=12), deque(maxlen=12)) for _ in CAMERAS]
        for name, queues in zip(CAMERAS, self.frames, strict=True):
            prefix = f"/hil/orbot/{name}" if remote_cameras else f"/apple_rl/{name}"
            for suffix, queue in zip(("image_raw", "depth/image_raw"), queues, strict=True):
                self.create_subscription(Image, prefix + "/" + suffix,
                    lambda msg, q=queue: q.append((stamp_ns(msg), msg)), qos_profile_sensor_data)
        self.report.update(object_pose_source="calibrated live chassis and wrist RGB-D",
                           fine_alignment="fresh depth-supported fruit stem, no preset fruit poses")

    def camera_pair(self, index, skew_ns):
        begin = self.get_clock().now().nanoseconds
        deadline = time.monotonic() + 8.
        retry = 0.
        while time.monotonic() < deadline:
            if self.remote_cameras and time.monotonic() >= retry:
                self.request.publish(Int64MultiArray(data=[index, begin]))
                retry = time.monotonic() + .5
            rclpy.spin_once(self, timeout_sec=.03)
            pair = latest_pair(*self.frames[index], begin, skew_ns)
            if pair is not None:
                rgb, depth, stamp = pair
                return image_array(rgb), depth_image(depth), stamp
        raise TimeoutError(f"No synchronized post-motion RGB-D frames from {CAMERAS[index]}")

    def read_overview(self, index):
        return self.camera_pair(index, 0)

    def fresh_wrist(self):
        return self.camera_pair(2, 25_000_000)

    def trace_grip(self, event, after, fruit=None, *, timeout=4.):
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            for row in self.events:
                if (row["event"] == event and row.get("sim_s", -1.) >= after
                        and (fruit is None or row.get("fruit") == fruit)):
                    return row
            rclpy.spin_once(self, timeout_sec=.03)
        raise TimeoutError(f"No physical {event} after the visual command")

    def verify_retained(self, fruit):
        rows = [row for row in self.events if row.get("fruit") == fruit]
        broken = next((row for row in rows if row["event"] == "break"), None)
        if broken is None or any(row["event"] in ("opened_grip", "grip_slipped")
                                 and row["sim_s"] > broken["sim_s"] for row in rows):
            raise RuntimeError("The actual grip was not retained until release")

    def execute(self, trajectory, *, carried=False):
        if list(trajectory.joint_names) != JOINTS:
            raise ValueError("Expected the mounted Lite6 controller joint order")
        self.wait_observation()
        limits = dict(speed=.055, rotation_rate=.28) if carried else {}
        samples, delays, duration, audit = retime(trajectory, resample, self.plant.pose, **limits)
        self.event("visual_trajectory_rates", **audit)
        self.send_samples(JOINTS, samples, delays)
        self.wait_joint_goal(dict(zip(JOINTS, samples[-1], strict=True)), duration + .15)

    def harvest_visible(self, output, environment=None):
        output.mkdir(parents=True, exist_ok=False)
        metrics = {"phase": "startup", "wrist": [], "selectable_fruit_source": "live RGB-D"}
        observation = self.wait_observation()
        base = observation["base_in_world"]
        metrics["observed_base_in_world"] = base
        self.environment({"base_in_world": base, "fruits": []}, geometry=environment)
        up = Rotation.from_quat(base[3:]).inv().apply([0., 0., 1.])
        try:
            model = visual_pick(self, output, up, metrics, observe_only=False)
            self.report.pop("held_fruit", None)
            self.report["harvested"].append(model)
            if self.manual_orchard:
                self.manual_drop_slots.append(metrics["carry"]["slot"])
            self.event("fruit_deposited", model=model, evidence=metrics["tray_after_stow"])
            return model
        except Exception as error:
            metrics["error"] = str(error)
            raise
        finally:
            (output / "result.json").write_text(json.dumps(metrics, indent=2) + "\n")
