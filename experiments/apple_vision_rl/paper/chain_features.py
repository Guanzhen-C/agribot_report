"""Candidate-aligned features from calibrated RGB-D and an image-space target cue."""

import math

import numpy as np
from scipy.spatial.transform import Rotation


SCHEMA = "candidate-aligned-rgbd-clearance-v1"
GRID = (8, 6, 8)
GEOMETRY_SIZE = math.prod(GRID)
FEATURE_SIZE = GEOMETRY_SIZE+10


def bake_observation(rgb, depth, target_uv, camera_in_base, fov):
    """The cue is a user/detector pixel, never a 3D target or an object ID."""
    if rgb.shape != (*depth.shape, 3) or not np.isfinite(camera_in_base).all():
        raise ValueError("Invalid calibrated RGB-D observation")
    if len(depth.shape) != 2 or len(camera_in_base) != 7:
        raise ValueError("Expected one depth image and a 7-component camera pose")
    height, width = depth.shape
    u, v = map(int, np.rint(target_uv))
    r = 7
    if not (r <= v < height-r and r <= u < width-r):
        raise ValueError("Target cue is outside the calibrated image interior")
    f = width/(2*math.tan(fov/2))
    yy, xx = np.mgrid[v-r:v+r+1, u-r:u+r+1]
    red, green, blue = rgb[yy, xx].astype(np.float32).transpose(2, 0, 1)
    z = depth[yy, xx]
    visible = (red >= 9) & (red >= 1.6*green+4) & (red >= 1.3*blue+4) & np.isfinite(z) & (z > .025) & (z < 2.)
    if np.count_nonzero(visible) < 7:
        raise ValueError("No red depth-supported target close to the image cue")
    # Seed from the closest supporting pixel, then keep the same depth layer.
    near_pixel = np.argmin(np.where(visible, (xx-u)**2+(yy-v)**2, np.inf))
    visible &= np.abs(z-z.flat[near_pixel]) < .045
    z = float(np.median(z[visible]))
    x, y = np.median(xx[visible]), np.median(yy[visible])
    origin = np.asarray(camera_in_base[:3])
    rotation = Rotation.from_quat(camera_in_base[3:])
    point = z*np.asarray([1., (width/2-x)/f, (height/2-y)/f])
    center = origin+rotation.apply(point+.032*point/np.linalg.norm(point))
    vr, ur = np.mgrid[:height:2, :width:2]
    measured = depth[vr, ur]
    ok = np.isfinite(measured) & (measured > .025) & (abs(measured-z) < .65)
    ranges = measured[ok]
    observed = np.column_stack([ranges, (width/2-ur[ok])*ranges/f, (height/2-vr[ok])*ranges/f])
    cloud = origin+rotation.apply(observed)
    cloud = cloud[np.linalg.norm(cloud-center, axis=1) > .049]
    return center, cloud, float(np.count_nonzero(visible)/(2*r+1)**2)


def candidate_basis(center, shoulder, gravity_up, azimuth):
    center, shoulder = np.asarray(center), np.asarray(shoulder)
    up = np.asarray(gravity_up)/np.linalg.norm(gravity_up)
    horizontal = center-shoulder
    horizontal -= np.dot(horizontal, up)*up
    if np.linalg.norm(horizontal) < 1e-6:
        raise ValueError("The estimated fruit and shoulder do not define a horizontal direction")
    horizontal /= np.linalg.norm(horizontal)
    direction = Rotation.from_rotvec(up*azimuth).apply(horizontal)
    return np.column_stack((direction, np.cross(up, direction), up))


def candidate_features(center, cloud, evidence, shoulder, gravity_up, azimuth, elevation):
    center, shoulder = np.asarray(center), np.asarray(shoulder)
    basis = candidate_basis(center, shoulder, gravity_up, azimuth)
    local = (cloud-center)@basis
    voxels, _ = np.histogramdd(local, bins=GRID, range=((-0.24, .20), (-.15, .15), (-.16, .27)))
    arm_relative = (center-shoulder)@basis
    # Truncated density limits dependence on the simulated depth sampling rate.
    occupancy = np.log1p(np.minimum(voxels, 12))/math.log(13.)
    tail = [*(arm_relative/.4), math.sin(azimuth), math.cos(azimuth), math.sin(elevation),
            math.cos(elevation), evidence, (center[2]-shoulder[2])/.4, np.linalg.norm(center-shoulder)/.6]
    feature = np.asarray([*occupancy.reshape(-1), *tail], dtype=np.float32)
    if feature.shape != (FEATURE_SIZE,) or not np.isfinite(feature).all():
        raise ValueError("Non-finite candidate features")
    return feature
