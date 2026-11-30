"""Persistent fruit-stem landmarks built from wrist depth and measured poses."""

import numpy as np
from scipy.spatial.transform import Rotation

from parked_scene import CAMERA,TCP,WRIST_FOV,wrist_orientation_in_shell
from .stem_match_plan import pose_gap


CROP = (slice(38,350,2),slice(226,414,2))
MIN_SPAN_M = .014
STRIPS = np.linspace(-.035,.035,15)
MAX_CHANGE_M = .0018
FRAGMENT_M = .0038
MIN_FRAGMENT_COUNT = 22

_u,_v = np.meshgrid(np.arange(CROP[1].start,CROP[1].stop,2),np.arange(CROP[0].start,CROP[0].stop,2))
_f = 320./np.tan(WRIST_FOV/2)
_raw = np.stack((np.ones_like(_u),(320.-_u)/_f,(240.-_v)/_f),axis=-1)
_rays = wrist_orientation_in_shell().apply(_raw.reshape(-1,3)).reshape(_raw.shape)


def _pose(data):
    pose = np.asarray(data,dtype=float)
    if pose.shape!=(7,) or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:])-1.)>.015:
        raise ValueError("Invalid measured camera-chain pose")
    return pose[:3],Rotation.from_quat(pose[3:])


def frame_transform(points, tcp1, base1, tcp2, base2):
    """Transform shell points between observations, with no fruit pose input."""
    points = np.asarray(points,dtype=float)
    p,a = _pose(tcp1)
    b,ba = _pose(base1)
    r,c = _pose(tcp2)
    d,da = _pose(base2)
    m = points.reshape(-1,3)
    world = b+ba.apply(p+a.apply(m-TCP))
    return (TCP+c.inv().apply(da.inv().apply(world-d)-r)).reshape(points.shape)


def features(rgb, depth, stand_off):
    if rgb.shape!=(480,640,3) or depth.shape!=(480,640) or not .018<=stand_off<=.087:
        raise ValueError("Expected native early/mid RGB-D and measured remaining advance")
    d = depth[CROP]
    valid = np.isfinite(d)&(d>.042)&(d<.28)
    xyz = CAMERA+_rays*np.where(valid,d,0.)[...,None]
    x,y,z = xyz.transpose(2,0,1)
    rel_z = z-TCP[2]-stand_off
    roi = valid&(np.abs(x)<.035)&(np.abs(y)<.019)&(np.abs(rel_z)<.024)
    rgb = rgb[CROP].astype(np.float32)/255.
    r,g,b = rgb.transpose(2,0,1)
    total = np.maximum(r+g+b,.1)
    xyz_feat = np.stack(((x+.010)/.035,y/.025,rel_z/.025,(d-(.075+stand_off))/.085))
    channels = np.concatenate((np.where(valid[None],xyz_feat.clip(-2.,2.),0.),
                np.stack([valid,roi,(r+g+b)/3.,(r-g)/total,(g-b)/total])))
    return channels.astype(np.float32),xyz.astype(np.float32),roi


def line_at(axis, x):
    """Intersect a finite estimated axis segment with the specified shell x plane."""
    a,b = np.asarray(axis,dtype=float)
    step = b-a
    if not np.isfinite(step).all() or abs(step[0])<.010:
        raise ValueError("Stem axis cannot be projected into the current jaw plane")
    t = (x-a[0])/step[0]
    if not -.55<=t<=1.55:
        raise ValueError("Jaw plane is too far from the supported axis")
    return a+t*step


def visible_axis(prob, xyz, roi, cutoff):
    good = roi&(prob>=cutoff)&np.isfinite(prob)
    points = []
    for lo,hi in zip(STRIPS[:-1],STRIPS[1:],strict=True):
        slab = xyz[good&(xyz[...,0]>=lo)&(xyz[...,0]<hi)]
        if len(slab)>=11 and np.ptp(slab[:,1])<.009 and np.ptp(slab[:,2])<.012:
            points.append(np.median(slab,axis=0))
    if len(points)<4:
        return None
    p = np.asarray(points)
    span = float(np.ptp(p[:,0]))
    if span<MIN_SPAN_M:
        return None
    slope,centre = np.polyfit(p[:,0],p[:,1:],1)
    error = np.linalg.norm(p[:,1:]-(p[:,0,None]*slope+centre),axis=1)
    if np.max(error)>.0022 or np.max(np.abs(slope))>.68 or abs(centre[0])>.017:
        return None
    ends = p[[0,-1],0]
    line = np.column_stack((ends,ends[:,None]*slope+centre))
    return dict(axis=line.tolist(),count=int(good.sum()),span_m=span,residual_m=float(np.sqrt(np.mean(error**2))))


def transport(observation, terminal):
    tcp0,b0 = observation["tcp"],observation["base"]
    tcp1,b1 = terminal["tcp"],terminal["base"]
    metres,ang = pose_gap(b0,b1)
    wrist,_ = pose_gap(tcp0,tcp1)
    age = (terminal["stamp"]-observation["stamp"])/1.e9
    if not .0<age<=10. or metres>.008 or ang>.035 or not .013<=wrist<=.112:
        raise ValueError("Anchor is stale, the base moved, or the wrist left its approach envelope")
    axis = frame_transform(observation["axis"],tcp0,b0,tcp1,b1)
    hit = line_at(axis,0.)
    if abs(hit[1])>.014 or abs(hit[2]-TCP[2])>.020:
        raise ValueError("Transported stem is outside the current jaw region")
    return axis


def corroborate(axis, terminal):
    prob,grid,roi = terminal["prob"],terminal["xyz"],terminal["roi"]
    eligible = roi&(prob>=terminal["cutoff"])&(grid[...,0]>=-.026)&(grid[...,0]<=-.008)
    points = grid[eligible]
    if len(points)<MIN_FRAGMENT_COUNT:
        return dict(verified=False,inliers=0,surface=int(len(points)))
    a,b = axis
    unit = (b-a)/np.linalg.norm(b-a)
    delta = points-a
    distance = np.linalg.norm(delta-(delta@unit)[:,None]*unit,axis=1)
    inliers = int(np.count_nonzero(distance<=FRAGMENT_M))
    return dict(verified=inliers>=MIN_FRAGMENT_COUNT and inliers>=.50*len(points),
                inliers=inliers,surface=int(len(points)),median_m=float(np.median(distance)))


def persistent(earlier, terminal, *, consensus=True, fragment=True):
    """Fuse independently observed axes, with short terminal support as a veto."""
    used = [x for x in earlier if x is not None]
    if len(used)<(2 if consensus else 1):
        return dict(valid=False,reason="insufficient independently observed stem axes")
    try:
        axes = [transport(r,terminal) for r in used]
        hits = [line_at(axis,0.) for axis in axes]
        if len(axes)>1:
            sep = abs(hits[0][1]-hits[1][1])
            other = abs(line_at(axes[0],-.010)[1]-line_at(axes[1],-.010)[1])
            if max(sep,other)>MAX_CHANGE_M or abs(hits[0][2]-hits[1][2])>.004:
                raise ValueError("Independent stage axes disagree after measured transport")
        if len(axes)==1:
            combine = axes[0]
        else:
            e = [np.stack((line_at(a,-.010),line_at(a,.005))) for a in axes]
            combine = np.mean(e,axis=0)
        hit = line_at(combine,0.)
    except ValueError as err:
        return dict(valid=False,reason=str(err))
    support = corroborate(combine,terminal) if fragment else None
    pass_ = not fragment or support["verified"]
    return dict(valid=pass_,reason=None if pass_ else "The end view does not corroborate the transported stem",
                offset_m=float(hit[1]),axis=combine.tolist(),fragment=support,
                transported_offsets_m=[float(h[1]) for h in hits])
