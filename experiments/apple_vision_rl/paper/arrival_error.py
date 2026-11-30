"""Express measured short-leg errors in the commanded base frame."""

import math

import numpy as np
from scipy.spatial.transform import Rotation


COMPONENTS = ("along_m", "cross_m", "height_m", "roll_rad", "pitch_rad", "yaw_rad")


def angles(pose):
    if len(pose) != 7 or not np.isfinite(pose).all() or not .99 <= math.hypot(*pose[3:]) <= 1.01:
        raise ValueError("Expected a finite pose and unit quaternion")
    return Rotation.from_quat(pose[3:]).as_euler("xyz")


def residual(nominal, arrived):
    old, new = angles(nominal), angles(arrived)
    dx, dy, dz = np.subtract(arrived[:3], nominal[:3])
    c, s = math.cos(old[2]), math.sin(old[2])
    return [float(dx*c+dy*s), float(-dx*s+dy*c), float(dz),
            *(math.remainder(a-b, math.tau) for a, b in zip(new, old, strict=True))]


def apply_residual(base, shift):
    roll, pitch, yaw = angles(base)
    if len(shift) != len(COMPONENTS) or not np.isfinite(shift).all():
        raise ValueError("Expected a six-component finite arrival residual")
    x, y, z = base[:3]
    along, cross, height, dr, dp, dh = shift
    c, s = math.cos(yaw), math.sin(yaw)
    return [float(x+along*c-cross*s), float(y+along*s+cross*c), float(z+height),
            *Rotation.from_euler("xyz", [roll+dr, pitch+dp, yaw+dh]).as_quat().tolist()]


def factorized(nominal, arrived):
    a, b, z, roll, pitch, yaw = residual(nominal, arrived)
    return {"nominal": list(nominal), "planar_only": apply_residual(nominal, [a, b, 0., 0., 0., yaw]),
            "tilt_height_only": apply_residual(nominal, [0., 0., z, roll, pitch, 0.]), "settled": list(arrived)}
