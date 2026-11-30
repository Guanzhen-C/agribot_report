"""Matched contact interventions about a native stem attachment point."""

import math
import random

import numpy as np
from scipy.spatial.transform import Rotation


SCHEMA = "fixed-tcp-native-stem-pivot-v1"
ANGLES_DEG = (-18, -10, 10, 18)
TCP_MATCH_M = .0015
TCP_MATCH_RAD = .012
BASE_MATCH_M = .004
BASE_MATCH_RAD = .014
BRANCH_MATCH_M = .001
RESET_HEIGHT_M = 2.


def schedule(seed, tree):
    middle = list(ANGLES_DEG)
    random.Random(f"{seed}:{tree}").shuffle(middle)
    return [dict(index=i, angle_deg=a) for i, a in enumerate((0, *middle, 0))]


def branch_point(world_pose, stem_m):
    p = np.asarray(world_pose)
    return p[:3]+Rotation.from_quat(p[3:]).apply([0., 0., stem_m])


def pivot(world_pose, stem_m, jaw_axis, angle_deg):
    """Tilt the rigid fruit about the native branch tip, toward the jaw axis."""
    first = Rotation.from_quat(world_pose[3:])
    direction = first.apply([0., 0., 1.])
    axis = np.cross(direction, jaw_axis)
    if not .034 <= stem_m <= .09 or abs(angle_deg) > max(ANGLES_DEG) or np.linalg.norm(axis) < .5:
        raise ValueError("Invalid local branch-pivot intervention")
    turn = Rotation.from_rotvec(math.radians(angle_deg)*axis/np.linalg.norm(axis))
    final = turn*first
    fixed = branch_point(world_pose, stem_m)
    socket = fixed-final.apply([0., 0., stem_m])
    return [*socket.tolist(), *final.as_quat().tolist()]


def pose_gap(first, second):
    dx = math.dist(first[:3], second[:3])
    dr = (Rotation.from_quat(first[3:]).inv()*Rotation.from_quat(second[3:])).magnitude()
    return float(dx), float(dr)


def comparable(tcp, base, reference_tcp, reference_base):
    m, r = pose_gap(tcp, reference_tcp)
    bm, br = pose_gap(base, reference_base)
    return m <= TCP_MATCH_M and r <= TCP_MATCH_RAD and bm <= BASE_MATCH_M and br <= BASE_MATCH_RAD
