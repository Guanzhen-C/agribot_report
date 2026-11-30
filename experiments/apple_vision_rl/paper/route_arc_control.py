"""Feedback on a registered forward arc, without access to simulator objects."""

from dataclasses import dataclass
import math

import numpy as np

from .cargo_curve import MAX_VX, MIN_VX, TRACK_M, TRACK_RAD
from .joint_routes import arc
from .terminal_stop import OVERSHOOT_LIMIT_M, bounded_brake, capture_egress


@dataclass(frozen=True)
class ForwardArc:
    start: tuple
    length: float
    curvature: float
    radius: float

    def __post_init__(self):
        if (len(self.start)!=3 or not all(map(math.isfinite,(*self.start,self.length,self.curvature,self.radius))) or
                self.radius<=0. or abs(self.curvature)>.9/self.radius or not 1. <= self.length <= 2. or
                abs(self.curvature*self.length)>=math.pi/2):
            raise ValueError("Arc exceeds the screened forward precision geometry")

    @property
    def goal(self):
        return arc(self.start,self.curvature,self.length)

    def project(self, xy, yaw):
        q = self.start[2]
        x, y = xy[0]-self.start[0], xy[1]-self.start[1]
        longitudinal, lateral = x*math.cos(q)+y*math.sin(q), -x*math.sin(q)+y*math.cos(q)
        k = self.curvature
        along = longitudinal if abs(k)<1e-9 else math.atan2(k*longitudinal,1.-k*lateral)/k
        p = arc(self.start,k,along)
        side = -(xy[0]-p[0])*math.sin(p[2])+(xy[1]-p[1])*math.cos(p[2])
        return along,side,math.remainder(yaw-p[2],math.tau)

    def can_brake(self, xy, yaw, twist):
        return capture_egress(xy,yaw,twist,self.goal,self.start) or bounded_brake(xy,yaw,twist,self.goal,self.start)

    def command(self, xy, yaw, twist):
        if not all(map(math.isfinite,(*xy,yaw,*twist))):
            raise ValueError("Nonfinite measured short-leg motion")
        along,side,heading = self.project(xy,yaw)
        remaining = self.length-along
        if along<-.06 or remaining < -OVERSHOOT_LIMIT_M or abs(side)>TRACK_M or abs(heading)>TRACK_RAD:
            raise ValueError("Observed base left the certified forward arc")
        if remaining<=.023 and self.can_brake(xy,yaw,twist):
            return None
        curve = self.curvature-6.*math.sin(heading)-11.*side
        k = float(np.clip(curve,-.92/self.radius,.92/self.radius))
        speed = min(MAX_VX,max(MIN_VX,.8*remaining))
        return speed,speed*k
