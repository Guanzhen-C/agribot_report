"""Measured acceptance for short approach and cargo legs in local simulation."""

import math


POSITION_M = .06
HEADING_RAD = .10
TRAVEL_M = .8
LINEAR_STOP_MPS = .03
ANGULAR_STOP_RADPS = .10
MAX_BRAKE_ENTRY_MPS = .12
BRAKE_DELAY_SEC = .12
BRAKE_ACCEL_MPS2 = .40
OVERSHOOT_LIMIT_M = .045


def pose_error(xy, yaw, target):
    return math.dist(target[:2], xy), abs(math.remainder(yaw-target[2], math.tau))


def capture_egress(xy, yaw, twist, target, start):
    if not all(map(math.isfinite, (*xy, yaw, *twist, *target, *start))):
        return False
    lateral, heading = pose_error(xy, yaw, target)
    return (lateral <= POSITION_M and heading <= HEADING_RAD and math.dist(xy, start[:2]) >= TRAVEL_M and
            abs(twist[0]) <= LINEAR_STOP_MPS and abs(twist[1]) <= ANGULAR_STOP_RADPS)


def bounded_brake(xy, yaw, twist, target, start):
    """Brake only when the current pose and a conservative stopping estimate fit."""
    if not all(map(math.isfinite, (*xy, yaw, *twist, *target, *start))):
        return False
    vx, wz = twist
    if not LINEAR_STOP_MPS < vx <= MAX_BRAKE_ENTRY_MPS or abs(wz) > ANGULAR_STOP_RADPS:
        return False
    if math.dist(xy, start[:2]) < TRAVEL_M:
        return False
    error, heading = pose_error(xy, yaw, target)
    stop_horizon = BRAKE_DELAY_SEC+vx/BRAKE_ACCEL_MPS2
    if error > POSITION_M or heading+stop_horizon*abs(wz) > HEADING_RAD:
        return False
    dist = BRAKE_DELAY_SEC*vx+vx*vx/(2*BRAKE_ACCEL_MPS2)
    stop = [xy[0]+math.cos(yaw)*dist, xy[1]+math.sin(yaw)*dist]
    # Nonsimulated actuator or localization delay cannot use this empirical bound.
    return math.dist(stop, target[:2])+dist*stop_horizon*abs(wz) <= POSITION_M


def beyond_egress_limit(xy, target, start):
    if not all(map(math.isfinite, (*xy, *target, *start))):
        return False
    c, s = math.cos(target[2]), math.sin(target[2])
    initial = c*(start[0]-target[0])+s*(start[1]-target[1])
    along = c*(xy[0]-target[0])+s*(xy[1]-target[1])
    return initial <= -TRAVEL_M and along >= OVERSHOOT_LIMIT_M
