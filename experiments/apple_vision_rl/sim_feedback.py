"""Immutable feedback for software-only manoeuvres driven by Gazebo ground truth."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class BaseFeedback:
    stamp_ns: int
    received_at: float
    pose: tuple[float, ...]
    twist: tuple[float, float]


@dataclass(frozen=True)
class ArmFeedback:
    stamp_ns: int
    received_at: float
    positions: tuple[float, ...]


def transit_veto(joints, hold, wall, clock_ns, expected):
    if hold is None or not hold[0] or wall-hold[1] > .50:
        return "finger_hold_missing_or_stale"
    if joints is None or wall-joints.received_at > .50 or not clock_ns-500_000_000 <= joints.stamp_ns <= clock_ns+100_000_000:
        return "arm_feedback_missing_or_stale"
    if (len(joints.positions) != len(expected) or not all(map(math.isfinite, (*joints.positions, *expected))) or
            any(abs(p-q) > .025 for p, q in zip(joints.positions, expected, strict=True))):
        return "arm_joint_deviation"
    return None


def feedback_veto(sample, clock_ns, wall, opened_ns, previous_ns, past_ns=250_000_000, future_ns=75_000_000):
    if sample is None:
        return "no_odometry"
    if wall-sample.received_at > .25:
        return "wall_stale"
    if sample.stamp_ns < opened_ns:
        return "before_leg"
    if sample.stamp_ns <= previous_ns:
        return "duplicate_or_out_of_order"
    if sample.stamp_ns < clock_ns-past_ns:
        return "simulation_stale"
    if sample.stamp_ns > clock_ns+future_ns:
        return "ahead_of_clock"
    if (not all(map(math.isfinite, (*sample.pose, *sample.twist))) or
            not .99 <= math.hypot(*sample.pose[3:]) <= 1.01):
        return "invalid_pose"
    return None
