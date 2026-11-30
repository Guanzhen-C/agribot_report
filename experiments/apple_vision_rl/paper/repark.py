"""Vision-driven, forward-only station proposals for a single locked fruit."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from .fruit_target import AMBIGUITY_M, BIND_RADIUS_M, FAR_SHOULDER_M, NEAR_SHOULDER_M
from .joint_stations import displacement, footprint_rectangle
from .visual_tracks import actual_coordinates


VIEW_REACH_M = .76
VIEW_MARGIN_PX = 24
STEPS_M = (.20, .24, .28, .32, .36, .40, .46, .52, .60)
FOOTPRINT_PAD_M = .02
SHORT_CROSSTRACK_M = .035
SHORT_HEADING_RAD = .10


def projected_pixel(point, camera, fov):
    x, y, z = Rotation.from_quat(camera[3:]).inv().apply(point-camera[:3])
    if x <= .04:
        return None
    focal = 160/math.tan(fov/2)
    return [float(160-focal*y/x), float(120-focal*z/x)]


def proposals(base, anchor, camera, fov, shoulder, grid, footprint):
    """Use only the measured base, optical center, robot geometry and the map."""
    if not np.isfinite([*base, *anchor, *camera, fov, *shoulder]).all():
        raise ValueError("Nonfinite repark observation")
    rot = Rotation.from_quat(base[3:])
    yaw = rot.as_euler("xyz")[2]
    start = [*base[:2], float(yaw)]
    rows = []
    for distance in STEPS_M:
        target = displacement(start, distance)
        predicted_base = [*target[:2], base[2], *base[3:]]
        in_base = rot.inv().apply(np.asarray(anchor)-predicted_base[:3])
        distance_to_shoulder = math.dist(in_base, shoulder)
        uv = projected_pixel(in_base, camera, fov)
        visible = uv is not None and 14 <= uv[0] < 306 and 14 <= uv[1] < 226
        reachable = NEAR_SHOULDER_M <= distance_to_shoulder <= FAR_SHOULDER_M and in_base[2] > .22
        swept = footprint_rectangle(footprint, FOOTPRINT_PAD_M, egress=distance)
        clear = grid.covers_footprint(start, swept)
        rows.append(dict(target=target, predicted_base=predicted_base, travel_m=distance,
                         distance_to_shoulder_m=distance_to_shoulder, projected_uv=uv,
                         map_clear=clear, optically_plausible=bool(visible and reachable),
                         score=abs(distance_to_shoulder-.35)+.10*distance))
    return sorted(rows, key=lambda row: row["score"])


def reacquire(anchor, candidates, base):
    """Match the existing world-space track once; never replace it with a new target."""
    if not candidates:
        return None
    points = actual_coordinates(candidates, base)
    ranked = sorted((math.dist(anchor, point), i) for i, point in enumerate(points))
    error, index = ranked[0]
    if not math.isfinite(error) or error > BIND_RADIUS_M or not candidates[index]["coarse_reach"]:
        return None
    if len(ranked) > 1 and ranked[1][0]-error < AMBIGUITY_M:
        return None
    return candidates[index], error


def short_drive_command(xy, yaw, start, target):
    """Bound a low-speed, near-straight segment; never drive in reverse."""
    if not all(map(math.isfinite, (*xy, yaw, *start, *target))):
        raise ValueError("Nonfinite short-leg position feedback")
    heading = target[2]
    fwd = np.array([math.cos(heading), math.sin(heading)])
    side = np.array([-fwd[1], fwd[0]])
    delta = np.asarray(xy)-start[:2]
    to_goal = np.asarray(target[:2])-xy
    travel, cross = float(delta@fwd), float(delta@side)
    remaining, side_goal = float(to_goal@fwd), float(to_goal@side)
    error = math.remainder(yaw-heading, math.tau)
    if travel < -.03 or abs(cross) > SHORT_CROSSTRACK_M or abs(error) > SHORT_HEADING_RAD:
        raise ValueError("Short-leg odometry left the checked straight corridor")
    if remaining <= .018:
        if math.dist(xy, target[:2]) > .04:
            raise ValueError("Short leg reached its longitudinal stop outside the target radius")
        return None
    speed = min(.10, max(.036, .95*remaining))
    turn = float(np.clip(2.4*(math.atan2(side_goal, max(remaining, .2))-error), -.60, .60))
    return speed, speed*turn
