"""Validate exact predicted TCP endpoints and retime only their execution."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .continuous_chunk import EXECUTE_STEPS, PERIOD_NS, prefix_targets
from .continuous_execution import SERVO_PERIOD_NS, bounded_initial_feedback


MAX_PREFIX_NS = 640_000_000
RATE_FRACTION = .85
MAX_CORRIDOR_M, MAX_CORRIDOR_RAD = .003, .035
ENDPOINT_M, ENDPOINT_RAD = .00015, .001


class Denied(ValueError):
    """A geometric or temporal violation in the current segment."""


@dataclass(frozen=True)
class TimedPrefix:
    samples: np.ndarray
    delays: np.ndarray
    segments: list
    skipped: str | None


def duration_ticks(step, rate):
    # Cubic ease-in/ease-out has peak derivative 1.5 at the midpoint.
    peak_seconds = 1.5 * float(np.max(np.abs(step) / (RATE_FRACTION * rate)))
    return max(PERIOD_NS // SERVO_PERIOD_NS, math.ceil(peak_seconds * 1.e9 / SERVO_PERIOD_NS))


def compile_timed_prefix(anchor, actions, observation_ns, now_ns, measured, lower, upper, rate,
                         solve_ik, collision_free, fk):
    first = prefix_targets(anchor, actions, observation_ns, now_ns, count=1)[0]
    start, lower, upper, rate = (np.asarray(x, dtype=np.float64) for x in (measured, lower, upper, rate))
    if (any(x.shape != (8,) or not np.isfinite(x).all() for x in (start, lower, upper, rate))
            or np.any(lower > upper) or np.any(rate <= 0.)
            or abs(float(start[-2:].sum()) - anchor[7]) > .0005):
        raise ValueError("Require causal eight-joint feedback and positive stock servo limits")
    start = bounded_initial_feedback(start, lower, upper)
    if not collision_free(start):
        raise Denied("The measured starting state is in collision")
    result, segments, last_reason = [start.copy()], [], None
    for count in range(1, EXECUTE_STEPS + 1):
        initial = result[-1]
        try:
            try:
                destination = first if count == 1 else prefix_targets(anchor, actions, observation_ns, now_ns, count=count)[-1]
            except ValueError as error:
                raise Denied(str(error)) from error
            try:
                solved = np.asarray(solve_ik(destination[:3], destination[3:7], initial[:6].copy()), dtype=np.float64)
            except (ValueError, RuntimeError) as error:
                raise Denied(str(error)) from error
            if solved.shape != (6,) or not np.isfinite(solved).all():
                raise Denied("No finite six-joint IK for the predicted endpoint")
            target = np.r_[solved, destination[7]/2., destination[7]/2.]
            if np.any((target < lower) | (target > upper)):
                raise Denied("Predicted endpoint exceeds joint position limits")
            step = target - initial
            ticks = duration_ticks(step, rate)
            if (ticks + len(result) - 1) * SERVO_PERIOD_NS > MAX_PREFIX_NS:
                raise Denied("Predicted prefix exceeds the fresh-observation execution horizon")

            position, orientation = fk(initial[:6])
            expected = Rotation.from_quat(destination[3:7])
            relative = (expected * orientation.inv()).as_rotvec()
            samples, errors = [], []
            for j in range(1, ticks + 1):
                u = j/ticks
                s = u*u*(3.-2.*u)
                point = initial + s*step
                measured_position, measured_orientation = fk(point[:6])
                xyz = position + s*(destination[:3] - position)
                r = Rotation.from_rotvec(s*relative) * orientation
                xyz_error = float(np.linalg.norm(measured_position - xyz))
                rot_error = float((measured_orientation*r.inv()).magnitude())
                m, rad = (ENDPOINT_M, ENDPOINT_RAD) if j == ticks else (MAX_CORRIDOR_M, MAX_CORRIDOR_RAD)
                if (not np.isfinite([xyz_error, rot_error]).all() or xyz_error > m or rot_error > rad):
                    raise Denied("Joint motion would leave the predicted Cartesian corridor")
                if not collision_free(point):
                    raise Denied("A retimed setpoint intersects the native collision scene")
                errors.append((xyz_error, rot_error))
                samples.append(point)
        except Denied as error:
            last_reason = str(error)
            if not segments:
                raise
            break
        result.extend(samples)
        segments.append(dict(ticks=ticks, goal=destination.tolist(), endpoint_error_m=errors[-1][0],
            endpoint_error_rad=errors[-1][1], peak_corridor_m=max(e[0] for e in errors),
            peak_corridor_rad=max(e[1] for e in errors), peak_stock_rate_fraction=1.5*float(np.max(abs(step)/rate))/(ticks*SERVO_PERIOD_NS/1.e9)))
    return TimedPrefix(np.asarray(result),np.r_[np.full(len(result)-1,SERVO_PERIOD_NS/1.e9),0.],segments,last_reason)
