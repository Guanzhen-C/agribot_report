"""A forward, curvature-limited terminal pose reference, for local simulation only."""

from dataclasses import dataclass
import math

import numpy as np

from .terminal_stop import BRAKE_ACCEL_MPS2, BRAKE_DELAY_SEC, OVERSHOOT_LIMIT_M, bounded_brake, capture_egress


CORRIDOR_M = .095
TRACK_M = .075
TRACK_RAD = .21
LOOKAHEAD_M = .12
MIN_VX = .039
MAX_VX = .106


@dataclass(frozen=True)
class CargoCurve:
    start: tuple
    goal: tuple
    length: float
    lateral_start: float
    slope_start: float
    curvature_limit: float

    @classmethod
    def from_poses(cls, start, goal, radius):
        if radius <= 0 or len(start) != 3 or len(goal) != 3 or not all(map(math.isfinite, (*start, *goal, radius))):
            raise ValueError("Invalid forward cargo reference inputs")
        c, s = math.cos(goal[2]), math.sin(goal[2])
        dx, dy = np.subtract(start[:2], goal[:2])
        length, lateral = float(-dx*c-dy*s), float(-dx*s+dy*c)
        heading = math.remainder(start[2]-goal[2], math.tau)
        if not .95 <= length <= 2.40 or abs(lateral) > .16 or abs(heading) > .24:
            raise ValueError("Cargo reference requires a short, approximately forward start")
        curve = cls(tuple(start), tuple(goal), length, lateral, math.tan(heading), 1./radius)
        # Cubic y'' is affine. Bounding it at both ends conservatively bounds curvature everywhere.
        if max(abs(curve.jet(s)[2]) for s in (0., length)) > .90*curve.curvature_limit:
            raise ValueError("Cargo reference would exceed the permissible steering envelope")
        return curve

    def jet(self, along):
        t = float(np.clip(along/self.length, 0., 1.))
        lateral, tangent = self.lateral_start, self.length*self.slope_start
        y = (2*t**3-3*t*t+1)*lateral+(t**3-2*t*t+t)*tangent
        slope = ((6*t*t-6*t)*lateral+(3*t*t-4*t+1)*tangent)/self.length
        second = ((12*t-6)*lateral+(6*t-4)*tangent)/self.length**2
        return y, slope, second

    def at(self, along):
        y, dy, _ = self.jet(along)
        x, yaw = along-self.length, self.goal[2]
        c, s = math.cos(yaw), math.sin(yaw)
        return [self.goal[0]+x*c-y*s, self.goal[1]+x*s+y*c, math.remainder(yaw+math.atan(dy), math.tau)]

    def samples(self):
        return [self.at(float(x)) for x in np.linspace(0., self.length, math.ceil(self.length/.02)+1)]

    def command(self, xy, yaw, twist):
        if not all(map(math.isfinite, (*xy, yaw, *twist))):
            raise ValueError("Nonfinite cargo pose feedback")
        c, s = math.cos(self.goal[2]), math.sin(self.goal[2])
        dx, dy = np.subtract(xy, self.goal[:2])
        along, lateral = float(dx*c+dy*s)+self.length, float(-dx*s+dy*c)
        remaining = self.length-along
        if (remaining <= .031 and
                self.can_stop(xy, yaw, twist)):
            return None
        ref, slope, second = self.jet(along)
        side = lateral-ref
        heading = math.remainder(yaw-self.goal[2]-math.atan(slope), math.tau)
        if along < -.04 or remaining < -OVERSHOOT_LIMIT_M or abs(side) > TRACK_M or abs(heading) > TRACK_RAD:
            raise ValueError("Cargo pose has left the certified forward tracking corridor")
        # Spatial feedback corrects heading while there is distance left for Ackermann steering.
        curvature = second/(1.+slope*slope)**1.5-6.*math.sin(heading)-11.*side
        curvature = float(np.clip(curvature, -.92*self.curvature_limit, .92*self.curvature_limit))
        speed = min(MAX_VX, max(MIN_VX, .8*remaining))
        return speed, speed*curvature

    def can_stop(self, xy, yaw, twist):
        return capture_egress(xy, yaw, twist, self.goal, self.start) or bounded_brake(xy, yaw, twist, self.goal, self.start)


def corridor_distances(poses, native):
    points, path = (np.asarray(a, dtype=float)[:, :2] for a in (poses, native))
    if len(path) < 2 or not np.isfinite(points).all() or not np.isfinite(path).all():
        raise ValueError("Cargo corridor needs a finite native path")
    a, steps = path[:-1], np.diff(path, axis=0)
    lengths = np.einsum("si,si->s", steps, steps)
    delta = points[:, None, :]-a
    t = np.clip(np.einsum("nsi,si->ns", delta, steps)/np.maximum(lengths, 1e-12), 0., 1.)
    return np.linalg.norm(delta-t[:, :, None]*steps, axis=-1).min(axis=1)


def preview_arc(xy, yaw, speed, wz, *, length=LOOKAHEAD_M):
    curvature = wz/speed
    distances = np.linspace(0., length, 7)
    heading = yaw+distances*curvature
    if abs(curvature) < 1e-5:
        x, y = xy[0]+distances*math.cos(yaw), xy[1]+distances*math.sin(yaw)
    else:
        x = xy[0]+(np.sin(heading)-math.sin(yaw))/curvature
        y = xy[1]+(math.cos(yaw)-np.cos(heading))/curvature
    return np.column_stack((x, y, heading)).tolist()


def braking_arc(xy, yaw, vx, wz):
    speed = abs(vx)
    if speed < 1e-5:
        return [[*xy, yaw], [*xy, yaw]]
    length = math.copysign(BRAKE_DELAY_SEC*speed+speed**2/(2.*BRAKE_ACCEL_MPS2), vx)
    return preview_arc(xy, yaw, vx, wz, length=length)
