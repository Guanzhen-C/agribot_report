"""Gripper-frame measurement of the native wrist image, without ground-truth fruit poses."""

import numpy as np

from parked_scene import CAMERA, TCP, WRIST_FOV, wrist_orientation_in_shell


SIDE_BINS_M = (0., .0025, .0045, .0065, .009)
STRIPS_M = ((-.032, -.023), (-.023, -.015), (-.015, -.006))


def camera_points(depth):
    """Use calibrated optical-axis range and the rigid wrist-camera transform."""
    depth = np.asarray(depth)
    if depth.shape != (480,640):
        raise ValueError("Expected the original calibrated 640 x 480 wrist image")
    half = depth[::2,::2]
    v,u = np.nonzero(np.isfinite(half)&(half>.024)&(half<.22))
    t = half[v,u]
    focal = 320./np.tan(WRIST_FOV/2)
    optical = np.column_stack((t,(320.-2*u)*t/focal,(240.-2*v)*t/focal))
    if len(optical)==0:
        return np.zeros((0,3))
    return CAMERA+wrist_orientation_in_shell().apply(optical)


def jaw_profile(points):
    """Collect symmetric depth support on the camera-visible side of the two jaws."""
    points = np.asarray(points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3 or not np.isfinite(points).all():
        raise ValueError("Need finite points in the measured gripper shell coordinates")
    x,y,z = points.T
    side = np.abs(y)
    band = (side < SIDE_BINS_M[-1]) & (np.abs(z-TCP[2]) < .012)
    sel = band & (x>=STRIPS_M[0][0]) & (x<STRIPS_M[-1][1])
    support = int(sel.sum())
    center = int((sel & (side<.0025)).sum())
    row = []
    for lo,hi in STRIPS_M:
        mask = band&(x>=lo)&(x<hi)
        count = int(mask.sum())
        hist = np.histogram(side[mask],SIDE_BINS_M)[0]/max(count,1)
        imbalance = abs(np.count_nonzero(y[mask]>0)-np.count_nonzero(y[mask]<0))/max(count,1)
        row.extend([*hist,imbalance,np.log1p(count)/8.])
    ratio = center/max(support,1)
    return np.array([*row,ratio,np.log1p(support)/9.],np.float32),float(ratio if support>=20 else -1.),support


def sensing(depth):
    return jaw_profile(camera_points(depth))
