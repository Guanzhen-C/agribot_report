"""Support-plane hypothesis for the unchanged rigid four-wheel orchard vehicle."""

from itertools import combinations
import math

import numpy as np

from .terrain_replay import support


def upper_support_plane(offsets, wheel_heights):
    design = np.column_stack([offsets, np.ones(4)])
    heights = np.asarray(wheel_heights, dtype=float)
    if design.shape != (4, 3) or heights.shape != (4,) or not np.isfinite([*design.ravel(), *heights]).all():
        raise ValueError("Expected four finite local tire support samples")
    feasible = []
    for contact in combinations(range(4), 3):
        rows = list(contact)
        if abs(np.linalg.det(design[rows])) < 1e-9:
            continue
        plane = np.linalg.solve(design[rows], heights[rows])
        if float(np.min(design @ plane - heights)) >= -1e-7:
            feasible.append(plane)
    if not feasible:
        raise ValueError("No nonpenetrating wheel support plane")
    # Prefer the lowest admissible center and then the gentlest slope.
    return min(feasible, key=lambda p: (p[2], np.linalg.norm(p[:2])))


def support_plane(mesh, offsets, x, y, yaw):
    heights = support(mesh, offsets, x, y, yaw)["wheel_ground_m"]
    sx, sy, height = upper_support_plane(offsets, heights)
    normal = np.array([-sx, -sy, 1.]) / math.hypot(sx, sy, 1.)
    return np.array([height, -math.asin(normal[1]), math.atan2(normal[0], normal[2])])
