"""Depth-localized visible stem segmentation and a signed jaw-plane intercept."""

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn

from parked_scene import CAMERA, TCP, WRIST_FOV, wrist_orientation_in_shell
from .stem_center_line import CORRECTION_GAIN, DEADBAND_M, MAX_SHIFT_M


CROP = (slice(220,460,2),slice(204,436,2))
STEM_RADIUS_M = .0018
STRIPS_M = np.linspace(-.030,.006,13)
FOCAL = 320./np.tan(WRIST_FOV/2)
U,V = np.meshgrid(np.arange(CROP[1].start,CROP[1].stop,2),np.arange(CROP[0].start,CROP[0].stop,2))
RAYS = np.stack((np.ones_like(U),(320.-U)/FOCAL,(240.-V)/FOCAL),axis=-1)
SHELL_RAYS = wrist_orientation_in_shell().apply(RAYS.reshape(-1,3)).reshape(RAYS.shape)


def stem_in_shell(fruit, stem_m, tcp, base):
    """The renderer geometry is a supervision label, never a policy input."""
    fruit,tcp,base = (np.asarray(p,dtype=float) for p in (fruit,tcp,base))
    if any(p.shape!=(7,) or not np.isfinite(p).all() for p in (fruit,tcp,base)) or not .03<=stem_m<=.08:
        raise ValueError("Expected measured fruit, TCP and base transforms and a native stem")
    world = fruit[:3]+Rotation.from_quat(fruit[3:]).apply([[0.,0.,-.003],[0.,0.,stem_m+.003]])
    in_base = Rotation.from_quat(base[3:]).inv().apply(world-base[:3])
    return TCP+Rotation.from_quat(tcp[3:]).inv().apply(in_base-tcp[:3])


def jaw_intercept(line):
    a,b = line
    if abs(b[0]-a[0]) < .012:
        raise ValueError("Stem is not observable across the registered jaw slabs")
    t = -a[0]/(b[0]-a[0])
    if not 0.<=t<=1.:
        raise ValueError("The measured jaw plane does not cross this stem")
    return float(a[1]+t*(b[1]-a[1]))


def features(rgb, depth):
    rgb,depth = np.asarray(rgb),np.asarray(depth)
    if rgb.shape!=(480,640,3) or depth.shape!=(480,640):
        raise ValueError("Use the calibrated native RGB-D sensor")
    d = depth[CROP]
    eligible = np.isfinite(d)&(d>.024)&(d<.22)
    xyz = CAMERA+SHELL_RAYS*np.where(eligible,d,0.)[...,None]
    x,y,z = xyz.transpose(2,0,1)
    roi = eligible&(x>=STRIPS_M[0])&(x<STRIPS_M[-1])&(np.abs(y)<.014)&(np.abs(z-TCP[2])<.022)
    colors = rgb[CROP].astype(np.float32)/255.
    r,g,b = colors.transpose(2,0,1)
    intensity = (r+g+b)/3.
    scale = np.maximum(r+g+b,.10)
    # Keep local depth shape around the candidate region, including occluders.
    geometry = [(x+.010)/.035,y/.025,(z-TCP[2])/.035,(d-.085)/.095]
    geom = np.where(eligible[None],np.stack(geometry).clip(-2.,2.),0.)
    channels = np.concatenate((geom,np.stack([eligible,roi,intensity,(r-g)/scale,(g-b)/scale])))
    return channels.astype(np.float32), xyz.astype(np.float32), roi


def surface_labels(xyz, roi, endpoints):
    a,b = endpoints
    direction = b-a
    distance = np.linalg.norm(direction)
    unit = direction/distance
    delta = xyz-a
    along = delta@unit
    radius = np.linalg.norm(delta-along[...,None]*unit,axis=-1)
    # Test actual depth points, so a closer occluder is not labeled as stem.
    return roi & (along>=-.0004)&(along<=distance+.0004)&(radius<=STEM_RADIUS_M+.00055)


class AxisMask(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Conv2d(9,16,3,padding=1),nn.GroupNorm(4,16),nn.SiLU(),
                         nn.Conv2d(16,24,3,padding=2,dilation=2),nn.GroupNorm(4,24),nn.SiLU(),
                         nn.Conv2d(24,16,3,padding=4,dilation=4),nn.GroupNorm(4,16),nn.SiLU(),
                         nn.Conv2d(16,1,1))


def soft_intercept(prob, channels):
    """Differentiable line fit in units of millimetres, with a small ridge."""
    wx = prob*channels[:,5]
    x,y = (channels[:,0]*.035-.010)*100.,channels[:,1]*25.
    weight = wx.sum((1,2)).clamp_min(1.e-5)
    mx,my = (wx*x).sum((1,2))/weight,(wx*y).sum((1,2))/weight
    dx,dy=x-mx[:,None,None],y-my[:,None,None]
    slope = (wx*dx*dy).sum((1,2))/((wx*dx*dx).sum((1,2))+.006*weight)
    return my-slope*mx


def fit_visible(prob, xyz, roi, cutoff):
    candidates = roi & np.isfinite(prob) & (prob>=cutoff)
    entries = []
    for low,high in zip(STRIPS_M[:-1],STRIPS_M[1:],strict=True):
        good = candidates&(xyz[...,0]>=low)&(xyz[...,0]<high)
        point = xyz[good]
        if len(point)<6 or np.ptp(point[:,1])>.008:
            continue
        entries.append([float(np.median(point[:,0])),float(np.median(point[:,1])),len(point)])
    if len(entries)<3 or np.ptp(np.asarray(entries)[:,0])<.006:
        return dict(valid=False,reason="insufficient visible stem slabs",support=entries)
    sample = np.array(entries)
    slope,offset = np.polyfit(sample[:,0],sample[:,1],1)
    residual = np.max(np.abs(sample[:,1]-offset-slope*sample[:,0]))
    valid = bool(abs(slope)<.60 and abs(offset)<.013 and residual<.0017)
    return dict(valid=valid,offset_m=float(offset),slope=float(slope),fit_residual_m=float(residual),support=entries,
                reason=None if valid else "visible stem estimate is not consistent across the jaw slabs")


def displacement(reading, gain=CORRECTION_GAIN):
    if not reading["valid"] or abs(reading["offset_m"])<DEADBAND_M:
        return 0.
    return float(np.clip(gain*reading["offset_m"],-MAX_SHIFT_M,MAX_SHIFT_M))
