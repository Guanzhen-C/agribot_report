"""Preflight whole-apple visibility from a native camera in the reference orchard."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation

from .fruit_target import RADIAL_APPLE_M


OVERVIEW_FOV = 1.25
FOREGROUND_MARGIN_M = .025


@dataclass
class WoodVisibility:
    triangles: np.ndarray

    def __post_init__(self):
        self.triangles = np.asarray(self.triangles,dtype=float)
        if self.triangles.ndim!=3 or self.triangles.shape[1:]!=(3,3) or not np.isfinite(self.triangles).all():
            raise ValueError("Visibility requires the native wood mesh in world coordinates")
        self.low, self.high = self.triangles.min(axis=1),self.triangles.max(axis=1)

    def occluded(self, eye, endpoints):
        if not len(endpoints):
            return np.zeros(0,dtype=bool)
        box = np.vstack((eye,endpoints))
        mesh = self.triangles[np.all(self.high>=box.min(axis=0),axis=1)&np.all(self.low<=box.max(axis=0),axis=1)]
        a,b,c = np.moveaxis(mesh,1,0)
        u,v = b-a,c-a
        offset = eye-a
        cross = np.cross(offset,u)
        end = np.asarray(endpoints)-eye
        dist = np.linalg.norm(end,axis=1)
        direction = end/dist[:,None]
        # Double-sided segment intersection, not just an infinite ray or a node-centre test.
        perp = np.cross(direction[:,None,:],v[None,:,:])
        determinant = np.einsum("ni,mni->mn",u,perp)
        valid = np.abs(determinant)>1e-11
        inverse = np.divide(1.,determinant,out=np.zeros_like(determinant),where=valid)
        bary_u = np.einsum("ni,mni->mn",offset,perp)*inverse
        bary_v = (direction@cross.T)*inverse
        t = (np.einsum("ni,ni->n",v,cross)[None,:])*inverse
        return (valid & (bary_u>=-1e-9) & (bary_v>=-1e-9) & (bary_u+bary_v<=1.+1e-9) &
                (t>.01) & (t<dist[:,None]-.002)).any(axis=1)


def camera_to_world(base, camera):
    world = Rotation.from_quat(base[3:])
    rotation = world*Rotation.from_quat(camera[3:])
    return np.asarray(base[:3])+world.apply(camera[:3]),rotation


def surface(eye, rotation, center, radius=RADIAL_APPLE_M):
    center = np.asarray(center)
    direction = center-eye
    distance = np.linalg.norm(direction)
    if not np.isfinite(distance) or distance<=radius:
        raise ValueError("An optical apple view cannot originate inside the apple")
    direction /= distance
    lateral = np.cross(rotation.apply([0.,0.,1.]),direction)
    if np.linalg.norm(lateral)<1e-6:
        lateral = np.cross(rotation.apply([0.,1.,0.]),direction)
    lateral /= np.linalg.norm(lateral)
    vertical = np.cross(direction,lateral)
    points = [center-radius*direction]
    for fraction, count in ((.4,8),(.8,16)):
        advance = radius*math.sqrt(1.-fraction**2)*direction
        for i in range(count):
            angle = math.tau*i/count
            points.append(center-advance+radius*fraction*(lateral*math.cos(angle)+vertical*math.sin(angle)))
    return np.array(points)


def inspect_view(wood, base, camera, center, *, shape=(480,640), fov=OVERVIEW_FOV, depth=None):
    eye, rotation = camera_to_world(base,camera)
    points = surface(eye,rotation,center)
    optical = rotation.inv().apply(points-eye)
    height,width = shape
    focal = .5*width/math.tan(.5*fov)
    valid_x = optical[:,0]>.05
    u = .5*width-focal*optical[:,1]/np.maximum(optical[:,0],.05)
    v = .5*height-focal*optical[:,2]/np.maximum(optical[:,0],.05)
    in_view = valid_x & (u>=14.) & (u<width-14.) & (v>=14.) & (v<height-14.)
    wood_hit = np.zeros(len(points),dtype=bool)
    wood_hit[in_view] = wood.occluded(eye,points[in_view])
    results = []
    for i in range(len(points)):
        d = None
        if depth is not None and in_view[i]:
            row,col = round(v[i]),round(u[i])
            patch = depth[row-1:row+2,col-1:col+2]
            patch = patch[np.isfinite(patch)&(patch>.04)&(patch<2.)]
            if patch.size>=5:
                d = float(np.median(patch))
        d_expected = float(optical[i,0])
        results.append(dict(uv=[float(u[i]),float(v[i])],expected_z_m=d_expected,in_view=bool(in_view[i]),
                            wood_hit=bool(wood_hit[i]),depth_m=d,
                            depth_foreground=None if d is None else d+FOREGROUND_MARGIN_M<d_expected))
    n = len(points)
    return dict(in_view=int(in_view.sum()),sampled=n,visible=int((in_view & ~wood_hit).sum()),
                foreground=sum(r["depth_foreground"] is True for r in results),
                valid_depth=sum(r["depth_m"] is not None for r in results),surface=results)
