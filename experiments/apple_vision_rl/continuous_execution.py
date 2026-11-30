"""Compile a predicted Cartesian prefix into checked 50 Hz Lite6 setpoints.

No ROS publisher or oracle target selection lives here. The caller supplies
seeded IK, collision checking and the simulator's current board/park guards.
"""

import numpy as np

from .continuous_chunk import PERIOD_NS, prefix_targets


SERVO_PERIOD_NS = 20_000_000
JAW_FEEDBACK_ROUNDOFF_M = 1.e-8


def bounded_initial_feedback(start, lower, upper):
    # The simulator reports tiny numerical residuals at the jaw's hard stops.
    tolerance = np.r_[np.zeros(6), np.full(2, JAW_FEEDBACK_ROUNDOFF_M)]
    if np.any((start < lower - tolerance) | (start > upper + tolerance)):
        raise ValueError("The measured starting state exceeds the arm or jaw limits")
    return np.clip(start, lower, upper)


def compile_prefix(anchor, actions, observation_ns, now_ns, measured_joints,
                   joint_lower, joint_upper, joint_max_rate, solve_ik, is_collision_free):
    targets = prefix_targets(anchor, actions, observation_ns, now_ns)
    start, lower, upper, rate = [np.asarray(x, dtype=np.float64)
                                 for x in (measured_joints, joint_lower, joint_upper, joint_max_rate)]
    if (any(x.shape != (8,) or not np.isfinite(x).all() for x in (start, lower, upper, rate))
            or np.any(lower > upper) or np.any(rate <= 0.)):
        raise ValueError("Expected the live six arm joints, two jaw joints and their servo limits")
    start = bounded_initial_feedback(start, lower, upper)
    if abs(float(start[-2:].sum()) - anchor[7]) > .0005:
        raise ValueError("Gripper feedback no longer matches the observation used for this chunk")
    if not is_collision_free(start):
        raise ValueError("The measured starting state is in collision")
    per_policy_tick = PERIOD_NS / 1.e9
    servo_ticks = PERIOD_NS // SERVO_PERIOD_NS
    command = [start]
    for target in targets:
        seed = command[-1]
        angles = np.asarray(solve_ik(target[:3], target[3:7], seed[:6].copy()), dtype=np.float64)
        if angles.shape != (6,) or not np.isfinite(angles).all():
            raise ValueError("No finite six-joint IK solution for the predicted pose")
        destination = np.r_[angles, target[7] / 2., target[7] / 2.]
        if np.any((destination < lower) | (destination > upper)):
            raise ValueError("Predicted pose exceeds the joint position limits")
        step = destination - seed
        if np.any(np.abs(step) > rate * per_policy_tick):
            raise ValueError("Predicted motion exceeds a joint speed or switches IK branch")
        for tick in range(1, servo_ticks + 1):
            point = seed + (tick / servo_ticks) * step
            if not is_collision_free(point):
                raise ValueError("Interpolated setpoint intersects the arm collision scene")
            command.append(point)
    positions = np.stack(command)
    return positions, np.r_[np.full(len(positions)-1, SERVO_PERIOD_NS / 1.e9), 0.]
