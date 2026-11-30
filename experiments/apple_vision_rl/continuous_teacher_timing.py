"""Retain the checked MoveIt geometry while slowing a research demonstration."""

import numpy as np
from scipy.spatial.transform import Rotation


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
