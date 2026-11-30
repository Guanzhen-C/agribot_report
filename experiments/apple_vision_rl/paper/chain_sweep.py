"""Sample visible, occluded and unobserved space along coarse tool/payload sweeps."""

import math
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .chain_features import FEATURE_SIZE, candidate_basis


SCHEMA = "rgbd-tool-payload-sweep-v2"
RETREATS = ((.05, .03), (.04, .02), (.04, .04), (.035, -.007))
PREGRASP_DISTANCE = .075
STEPS, CHANNELS = 7, 5
APPROACH_SIZE = STEPS * 2 * CHANNELS
RETREAT_SIZE = STEPS * 3 * CHANNELS
SWEEP_SIZE = FEATURE_SIZE + APPROACH_SIZE + len(RETREATS) * RETREAT_SIZE
APPROACH_WIDTH, RETREAT_WIDTH = 12, 16
PROBE_FOV = 1.1
FRACTION = np.linspace(0., 1., STEPS)[:, None]
RAY_OFFSETS = np.concatenate((np.zeros((1, 3)), .78*np.eye(3), -.78*np.eye(3)))


def shoulder_in_base(urdf):
    """The origin of joint 1 is invariant to the arm joint angles."""
    robot = ET.parse(urdf)
    mounts = []
    for name, parent, child in (("manipulator_mount_joint", "base_link", "manipulator_link_base"),
                                ("manipulator_joint1", "manipulator_link_base", "manipulator_link1")):
        joint = robot.find(f"joint[@name='{name}']")
        if (joint is None or joint.find("parent").get("link") != parent or
                joint.find("child").get("link") != child or joint.find("origin") is None):
            raise ValueError(f"Unexpected Lite6 calibration joint: {name}")
        origin = joint.find("origin")
        mounts.append(tuple(np.asarray(list(map(float, origin.get(attr, "0 0 0").split()))) for attr in ("xyz", "rpy")))
    (base, angles), (shoulder, _) = mounts
    return base+Rotation.from_euler("xyz", angles).apply(shoulder)


class SweepView:
    def __init__(self, rgb, depth, camera, fov, center, cloud):
        self.rgb, self.depth = rgb, np.asarray(depth)
        self.origin, self.inverse = np.asarray(camera[:3]), Rotation.from_quat(camera[3:]).inv()
        self.center = np.asarray(center)
        self.height, self.width = self.depth.shape
        self.focal = self.width/(2*math.tan(fov/2))
        self.tree = cKDTree(cloud) if len(cloud) else None

    def ray_support(self, samples):
        optical = self.inverse.apply(samples-self.origin)
        forward, left, up = optical.T
        valid_z = forward > .025
        divisor = np.where(valid_z, forward, 1.)
        u = np.rint(self.width/2-self.focal*left/divisor).astype(int)
        v = np.rint(self.height/2-self.focal*up/divisor).astype(int)
        image = valid_z & (u >= 0) & (u < self.width) & (v >= 0) & (v < self.height)
        u, v = np.clip(u, 0, self.width-1), np.clip(v, 0, self.height-1)
        z = self.depth[v, u]
        observed = image & np.isfinite(z) & (z > .025)
        margin = .012
        free = observed & (z-forward > margin)
        surface = observed & (np.abs(z-forward) <= margin)
        red, green, blue = self.rgb[v, u].astype(np.float32).T
        fruit = surface & (red >= 9) & (red >= 1.6*green+4) & (red >= 1.3*blue+4)
        # The intended fruit is not an obstacle penalty. Its surface still occludes the scene behind it.
        idx = np.flatnonzero(fruit)
        if len(idx):
            ray = np.column_stack((np.ones(len(idx)), (self.width/2-u[idx])/self.focal,
                                  (self.height/2-v[idx])/self.focal))
            fruit[idx] = np.linalg.norm(self.inverse.inv().apply(ray*z[idx, None])+self.origin-self.center, axis=1) < .054
        surface &= ~fruit
        return np.column_stack((surface, free, observed & ~(surface | free), ~observed))

    def profile(self, spatial, radii):
        balls = spatial.reshape(-1, 3)
        radii = np.broadcast_to(radii, spatial.shape[:2]).reshape(-1)
        probes = balls[:, None, :]+radii[:, None, None]*RAY_OFFSETS
        support = self.ray_support(probes.reshape(-1, 3)).reshape(len(balls), len(RAY_OFFSETS), 4).mean(axis=1)
        if self.tree is None:
            margin = np.ones(len(balls))
        else:
            distances, _ = self.tree.query(balls, distance_upper_bound=.15)
            margin = np.clip((distances-radii)/.10, -.5, 1.)
        return np.column_stack((margin, support)).reshape(-1)

    def features(self, prefix, shoulder, gravity_up, azimuth, elevation):
        horizontal, _, up = candidate_basis(self.center, shoulder, gravity_up, azimuth).T
        direction = math.cos(elevation)*horizontal+math.sin(elevation)*up
        grasp = self.center+.052*up
        shell = grasp-.064*direction
        finger = grasp-.014*direction
        # Approximate the local tool profile; MoveIt still checks the whole arm and payload.
        tool = np.stack((shell, finger))
        loaded = np.concatenate((tool, self.center[None, :]), axis=0)
        approach = self.profile(tool-FRACTION[:, None, :]*PREGRASP_DISTANCE*direction, [.023, .015])
        exits = [self.profile(loaded-FRACTION[:, None, :]*(reach*horizontal+drop*up), [.023, .015, .035])
                 for reach, drop in RETREATS]
        return np.concatenate((prefix, approach, *exits), dtype=np.float32)
