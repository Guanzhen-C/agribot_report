"""Bounded single-pad contact fallback for the private orchard simulation."""

import math

import numpy as np
from scipy.spatial.transform import Rotation


END_WINDOW_M = .012
MAX_PAD_DEPTH_M = .0015
FINGERS = {"manipulator_finger1", "manipulator_finger2"}


def pad_contacts(validity, remaining_m):
    if validity.valid:
        return set(), 0.
    if not math.isfinite(remaining_m) or remaining_m > END_WINDOW_M or not validity.contacts:
        raise RuntimeError("Obstacle outside the terminal pad-contact allowance")
    names = set()
    depth = 0.
    for contact in validity.contacts:
        bodies = {contact.contact_body_1: contact.body_type_1, contact.contact_body_2: contact.body_type_2}
        pads = bodies.keys() & FINGERS
        if (len(bodies) != 2 or len(pads) != 1 or bodies.get("orchard_branches") != 1 or
                bodies[next(iter(pads))] != 0 or not 0. <= contact.depth <= MAX_PAD_DEPTH_M):
            raise RuntimeError("Unapproved collision or pad compression greater than 1.5 mm")
        names.update(pads)
        depth = max(depth, contact.depth)
    return names, depth


def checked_path(samples, initial, fk, goal, valid_state):
    if (len(samples) < 2 or not np.isfinite(samples).all() or
            np.max(np.abs(samples[0] - initial)) > .005 or
            np.max(np.sum(np.abs(np.diff(samples, axis=0)), axis=0)) > .30):
        raise RuntimeError("Invalid or discontinuous short Cartesian approach")
    line = goal - fk(initial)[0]
    straight = float(np.linalg.norm(line))
    if not .005 <= straight <= .065:
        raise RuntimeError("Soft-contact approach is not a short final stroke")
    forward = line / straight
    touched, worst, checked = set(), 0., 0
    before = initial
    for following in samples:
        delta = following - before
        divisions = max(1, int(np.ceil(np.max(np.abs(delta)) / .004)))
        for weight in np.linspace(0., 1., divisions + 1)[1:]:
            q = before + weight * delta
            point, _ = fk(q)
            distance = goal - point
            forward_distance = float(distance @ forward)
            if (np.linalg.norm(distance - forward_distance * forward) > .002 or
                    not -.002 <= forward_distance <= straight + .002):
                raise RuntimeError("Resampled approach does not stay on the verified final line")
            fingers, depth = pad_contacts(valid_state(q), float(np.linalg.norm(distance)))
            touched |= fingers
            if len(touched) > 1:
                raise RuntimeError("Both gripper pads would contact wood")
            worst = max(worst, depth)
            checked += 1
        before = following
    if not touched:
        raise RuntimeError("No measured shallow pad contact explains the strict refusal")
    return dict(samples_checked=checked, allowed_pad=next(iter(touched)), peak_depth_m=worst)


def plan(arm, start, target):
    from agribot_hil_apple.harvest import FINGERS as joints_fingers, JOINTS, resample
    from experiments.apple_vision_rl.paper import orchard_physical_pick as fixture
    from moveit_msgs.srv import GetCartesianPath, GetStateValidity

    state = dict(zip(start.joint_state.name, start.joint_state.position, strict=True))
    initial = np.array([state[n] for n in JOINTS])
    grip = [state[n] for n in joints_fingers]
    if not arm.parking_engaged or min(grip) < .007:
        raise RuntimeError("Soft contact requires a fixed base and open gripper")

    # Only generate IK here. Never send it without collision-checking the retimed samples below.
    request = GetCartesianPath.Request(start_state=start, group_name="arm", link_name="manipulator_tcp",
                                       waypoints=[target], max_step=.001, avoid_collisions=False,
                                       max_velocity_scaling_factor=.20, max_acceleration_scaling_factor=.25)
    request.header.frame_id = "base_link"
    response = arm.call("/compute_cartesian_path", GetCartesianPath, request)
    path = response.solution.joint_trajectory
    if response.error_code.val != 1 or response.fraction < .999 or list(path.joint_names) != JOINTS:
        raise RuntimeError("No complete arm IK for the final stroke")
    samples, _, _, _ = fixture.retime(path, resample, arm.plant.pose)
    goal = np.array([target.position.x, target.position.y, target.position.z])
    orientation = Rotation.from_quat([target.orientation.x, target.orientation.y, target.orientation.z,
                                      target.orientation.w])
    finish, attitude = arm.plant.pose(samples[-1])
    if np.linalg.norm(finish - goal) > .002 or (attitude * orientation.inv()).magnitude() > .014:
        raise RuntimeError("Soft-contact path misses the verified fruit stem pose")

    def valid_state(q):
        return arm.call("/check_state_validity", GetStateValidity,
                        GetStateValidity.Request(robot_state=arm.state([*q, *grip]), group_name="arm"))

    if not valid_state(initial).valid:
        raise RuntimeError("Starting state is not strictly collision-free")
    if len(samples) > 250:
        raise RuntimeError("Soft-contact certification exceeds the short-motion budget")
    evidence = checked_path(samples, initial, arm.plant.pose, goal, valid_state)
    if max(abs(arm.joints[n] - state[n]) for n in JOINTS) > .005:
        raise RuntimeError("Arm state drifted while checking shallow contact")
    return path, evidence
