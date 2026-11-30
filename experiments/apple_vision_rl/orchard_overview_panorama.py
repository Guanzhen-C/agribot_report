"""Reproject only actually observed chassis RGB rays onto a fixed panorama."""

from functools import lru_cache
import math

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial.transform import Rotation


SCHEMA = "original-orchard-base-azimuth-panorama-v1"
MOUNT = (.06, .18, .88, 0., .52, -.28)
STOCK_FOV, WIDE_FOV = 1.25, math.radians(104.)
CAMERA_YAW = {"center": 0., "left": math.radians(55.), "right": math.radians(-55.)}
HORIZONTAL = (-108.,108.)
VERTICAL = (-74.,15.)
SCOPE = "wide_panorama_full_task"


def document():
    return dict(schema=SCHEMA,azimuth_deg=list(HORIZONTAL),elevation_deg=list(VERTICAL),
        mount=list(MOUNT),directions_yaw_rad=CAMERA_YAW.copy(),lens_horizontal_rad=WIDE_FOV,
        view_order=["wrist_rgb","chassis_rgb_panorama"],size=[256,256],unobserved="black")


def require_mount(mount):
    if not np.allclose(mount,MOUNT,rtol=0.,atol=1.e-8):
        raise ValueError("The original calibrated chassis-camera mount changed")


@lru_cache(maxsize=6)
def ray_table(camera, lens):
    if camera not in CAMERA_YAW or not any(math.isclose(lens,v,abs_tol=1.e-8,rel_tol=0.) for v in (STOCK_FOV,WIDE_FOV)):
        raise ValueError("Only an actually registered orchard lens and direction can project")
    lo,hi = HORIZONTAL
    down,up = VERTICAL
    x = (np.arange(256,dtype=float)+.5)/256.
    az = MOUNT[-1]+np.deg2rad(hi-x*(hi-lo))
    elevation = np.deg2rad(up-x*(up-down))
    a,b = np.meshgrid(az,elevation)
    vectors = np.stack((np.cos(a)*np.cos(b),np.sin(a)*np.cos(b),np.sin(b)),axis=-1)
    axis = Rotation.from_euler("z",CAMERA_YAW[camera])*Rotation.from_euler("xyz",MOUNT[3:])
    d = axis.inv().apply(vectors.reshape(-1,3)).reshape(256,256,3)
    forward = d[:,:,0]
    focal = 128./math.tan(lens/2.)
    px = 127.5-focal*d[:,:,1]/np.maximum(forward,1.e-5)
    py = 95.5-focal*d[:,:,2]/np.maximum(forward,1.e-5)
    valid = (forward>0.)&(px>=0.)&(px<=255.)&(py>=0.)&(py<=191.)
    return np.stack((np.clip(py,0.,191.),np.clip(px,0.,255.))),np.where(valid,forward,-1.)


def project(images, center_fov=WIDE_FOV):
    if set(images) not in ({"center"},set(CAMERA_YAW)):
        raise ValueError("Require central-only legacy rays or all three synchronized live views")
    if len(images)>1 and not math.isclose(center_fov,WIDE_FOV,abs_tol=1.e-8,rel_tol=0.):
        raise ValueError("Same calibrated wide lens required for all live directions")
    result = np.zeros((3,256,256),dtype=np.uint8)
    best = np.zeros((256,256))
    for camera in CAMERA_YAW:
        if camera not in images:
            continue
        src = np.asarray(images[camera])
        if src.shape!=(3,256,256) or src.dtype!=np.uint8:
            raise ValueError("Read original RGB using the native 256x256 letterbox")
        grid, weight = ray_table(camera,center_fov if camera=="center" else WIDE_FOV)
        accepted = weight>best
        for c in range(3):
            result[c][accepted] = map_coordinates(src[c,32:224],grid[:,accepted],
                                                   order=1,mode="nearest",prefilter=False)
        best[accepted] = weight[accepted]
    return result
