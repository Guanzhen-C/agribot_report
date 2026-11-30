"""Calibrated, object-ID-free inputs for wrist-camera recovery."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from parked_scene import CAMERA, TCP, wrist_orientation_in_shell
from .fruit_target import RADIAL_APPLE_M


HYPOTHESES = ((0.,.06),(35.,.06),(-35.,.06),(0.,.13),(35.,.13),(-35.,.13))
ROLLS = (0.,-35.,35.)
VIEW_RADIUS_M = .24
MAX_CUE_DELTA_M = .055
MIN_PARALLAX_M = .052
MAX_REPEAT_DELTA_M = .025


def depth_cue(raw, camera, fov, uv):
    if raw.shape!=(480,640) or not all(map(math.isfinite,(*camera,fov))) or not .05<fov<math.pi:
        raise ValueError("Use the native calibrated forward camera")
    u,v = uv
    if not 12<=u<628 or not 12<=v<468:
        raise ValueError("Image point is too close to the camera border")
    patch = raw[v-2:v+3,u-2:u+3]
    good = patch[np.isfinite(patch)&(patch>.07)&(patch<1.25)]
    if len(good)<15 or np.quantile(good,.8)-np.quantile(good,.2)>.037:
        raise ValueError("Image point has no coherent measured depth surface")
    f = 320./math.tan(fov/2.)
    p = float(np.median(good))*np.array([1.,(320.-u)/f,(240.-v)/f])
    return np.asarray(camera[:3])+Rotation.from_quat(camera[3:]).apply(p+RADIAL_APPLE_M*p/np.linalg.norm(p))


def gaze(cue, shoulder, hypothesis, roll):
    if len(cue)!=3 or len(shoulder)!=3 or not np.isfinite([*cue,*shoulder,*hypothesis,roll]).all():
        raise ValueError("Unexpected wrist gaze input")
    yaw, lift = hypothesis
    h = np.asarray(cue)-shoulder
    if not .12<=np.linalg.norm(h)<=.60 or np.linalg.norm(h[:2])<.08:
        raise ValueError("Approximate target is outside the observation envelope")
    h[2] = 0.
    h = Rotation.from_euler("z",yaw,degrees=True).apply(h/np.linalg.norm(h))
    eye = np.asarray(cue)-VIEW_RADIUS_M*h+[0.,0.,lift]
    forward = np.asarray(cue)-eye
    forward /= np.linalg.norm(forward)
    left = np.cross([0.,0.,1.],forward)
    left /= np.linalg.norm(left)
    camera = Rotation.from_matrix(np.column_stack((forward,left,np.cross(forward,left))))
    shell = camera*Rotation.from_euler("x",roll,degrees=True)*wrist_orientation_in_shell().inv()
    tcp = eye+shell.apply(TCP-CAMERA)
    if not .31<=tcp[2]<=.94 or math.dist(tcp,shoulder)>.53:
        raise ValueError("Requested viewing TCP is outside the checked admission envelope")
    return tcp,shell.as_quat()


def qualified(candidates, cue):
    nearby = [row for row in candidates if row["coarse_reach"] and
              math.dist(cue,row["center_in_base"])<=MAX_CUE_DELTA_M]
    return nearby[0] if len(nearby)==1 else None


def corroborates(previous, current):
    return (current["stamp_ns"]>previous["stamp_ns"] and
            math.dist(previous["camera"][:3],current["camera"][:3])>=MIN_PARALLAX_M and
            math.dist(previous["target"]["center_in_base"],current["target"]["center_in_base"])<=MAX_REPEAT_DELTA_M)
