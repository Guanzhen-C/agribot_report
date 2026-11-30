"""Causal wrist-depth history and measured approach motion for the original orchard."""

from dataclasses import dataclass
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from parked_scene import CAMERA, TCP, VIEW_DISTANCE, WRIST_FOV, MountedArm, wrist_orientation_in_shell
from task_vla_wire import Action, SCHEMA as BASE_SCHEMA, STATE_DIMS
from vla_wire import DEPTH_ROI


SCHEMA = "lite6-measured-approach-history-v1"
STATE_SIZE = STATE_DIMS[BASE_SCHEMA]+3
NEAR, FAR = .075,.18
DEPTH_MIN_MATCHES = 8
DEPTH_TOLERANCE_M = .007
WIDTH, HEIGHT = 640,480
ROWS, COLS = [np.arange(span.start,span.stop) for span in DEPTH_ROI]
FOCAL = .5*WIDTH/math.tan(.5*WRIST_FOV)
ENCODED_GRID = (ROWS,COLS,NEAR,FAR)
RAW_GRID = (np.arange(44,300,2),np.arange(128,512,2),.035,.42)


def original_pixels(plane):
    """Undo only the exact nearest resampling, preserving the original valid-depth mask."""
    if plane.shape != (256,256) or plane.dtype != np.uint8:
        raise ValueError("Use the original encoded wrist depth")
    ix,iy = (np.searchsorted(np.arange(256)*len(ax)//256,np.arange(len(ax))) for ax in (ROWS,COLS))
    p = plane[ix[:,None],iy]
    return np.where(p>=100,FAR-(FAR-NEAR)*(p.astype(float)-100.)/155.,np.nan)


def points(depth, grid):
    rows,cols,*_ = grid
    y,x = np.nonzero(np.isfinite(depth))
    d = depth[y,x]
    return np.column_stack((d, (.5*WIDTH-cols[x])*d/FOCAL, (.5*HEIGHT-rows[y])*d/FOCAL))


def register(old, old_pose, current, new_pose, grid):
    origin, att = old_pose
    here, orientation = new_pose
    rows,cols,near,far = grid
    original = points(old,grid)
    if not len(original):
        return dict(matched=0,eligible=0,depth_travel_m=None,support=0.)
    transformed = orientation.inv().apply(att.apply(original)+origin-here)
    forward = transformed[:,0]
    keep = (forward>=near) & (forward<=far)
    xyz,start_depth = transformed[keep],original[keep,0]
    z = xyz[:,0]
    c = np.rint((.5*WIDTH-FOCAL*xyz[:,1]/z-cols[0])/(cols[1]-cols[0])).astype(int)
    r = np.rint((.5*HEIGHT-FOCAL*xyz[:,2]/z-rows[0])/(rows[1]-rows[0])).astype(int)
    valid = (r>=0)&(r<len(rows))&(c>=0)&(c<len(cols))
    r,c,z,start_depth = r[valid],c[valid],z[valid],start_depth[valid]
    if not len(r):
        return dict(matched=0,eligible=0,depth_travel_m=None,support=0.)
    # A pixel receives only the foremost reprojected point, as in the measured depth image.
    by_depth = np.argsort(z,kind="stable")
    _,cells = np.unique((r*len(cols)+c)[by_depth],return_index=True)
    i = by_depth[cells]
    actual = current[r[i],c[i]]
    hit = np.isfinite(actual)&(np.abs(actual-z[i])<=DEPTH_TOLERANCE_M)
    count = int(hit.sum())
    usable = count>=DEPTH_MIN_MATCHES
    return dict(matched=count,eligible=len(i),support=float(count/len(i)) if usable else 0.,
                depth_travel_m=float(np.median(start_depth[i][hit]-actual[hit])) if usable else None)


@dataclass
class Frame:
    tcp: np.ndarray
    axis: np.ndarray
    camera: tuple
    depth: np.ndarray
    grid: tuple


class History:
    def __init__(self, urdf):
        self.arm = MountedArm(ET.parse(Path(urdf)).getroot())
        self.anchor = None

    def frame(self, images, raw, depth_m=None):
        if images.shape != (3,3,256,256) or raw.shape != (24,) or not np.isfinite(raw).all():
            raise ValueError("Require calibrated native images and a complete mounted arm observation")
        joints = np.arctan2(raw[8:14],raw[14:20])
        _,angle = self.arm.pose(joints)
        tcp = raw[2:5]*.5
        axis = np.asarray(raw[5:8],dtype=float)
        if abs(np.linalg.norm(axis)-1.)>.005 or np.linalg.norm(angle.apply([0,0,1])-axis)>.04:
            raise ValueError("Measured joint orientation is inconsistent with the wrist calibration")
        origin = tcp+angle.apply(CAMERA-TCP)
        if depth_m is None:
            depth = original_pixels(images[1,0])
            grid = ENCODED_GRID
        else:
            if depth_m.shape != (HEIGHT,WIDTH):
                raise ValueError("Original wrist depth must be 640 by 480")
            grid = RAW_GRID
            rows,cols,near,far = grid
            cropped = depth_m[np.ix_(rows,cols)]
            depth = np.where(np.isfinite(cropped)&(cropped>=near)&(cropped<=far),cropped,np.nan)
        return Frame(tcp,axis,(origin,angle*wrist_orientation_in_shell()),depth,grid)

    def measure(self, frame, *, use_depth):
        anchor = self.anchor
        if anchor is None:
            return np.zeros(3,dtype=np.float32),dict(active=False)
        diff = frame.tcp-anchor.tcp
        travel = float(diff@anchor.axis)
        lateral = float(np.linalg.norm(diff-travel*anchor.axis))
        angular = (anchor.camera[1].inv()*frame.camera[1]).magnitude()
        if abs(travel)>.105 or lateral>.018 or angular>.075:
            return np.zeros(3,dtype=np.float32),dict(active=False,why="not_the_same_local_approach")
        evidence = (register(anchor.depth,anchor.camera,frame.depth,frame.camera,frame.grid)
                    if use_depth and frame.grid is anchor.grid else
                    dict(matched=0,eligible=0,support=0.,depth_travel_m=None))
        observed = evidence["depth_travel_m"]
        progress = np.array([np.clip(2.*travel/VIEW_DISTANCE-1.,-1.2,1.4),
                             np.clip(observed/VIEW_DISTANCE,-1.2,1.4) if observed is not None else 0.,
                             evidence["support"]],dtype=np.float32)
        return progress,dict(active=True,axis_travel_m=travel,lateral_m=lateral,
                             orientation_delta_rad=float(angular),**evidence)


def corpus(urdf, path, before, after, *, use_depth):
    """Only the independently witnessed two open-jaw frames get history inputs."""
    with np.load(path,allow_pickle=False) as data:
        history = History(urdf)
        history.anchor = history.frame(data["views"][before],data["state"][before])
        future = history.frame(data["views"][after],data["state"][after])
        if (data["actions"][before],data["actions"][after])!=(Action.ADVANCE,Action.CLOSE):
            raise ValueError("History must straddle one verified physical advance")
        return {k: history.measure(f,use_depth=use_depth) for k,f in ((before,history.anchor),(after,future))}


def geometric_baseline(witness):
    """Strong scalar-motion comparator, not used to dispatch VLA or authorize a close."""
    if not witness.get("active"):
        return "ABSTAIN"
    d = witness["axis_travel_m"]
    if .071 <= d <= .079 and witness["lateral_m"]<=.003:
        return "CLOSE"
    if -.003<=d<.071:
        return "ADVANCE"
    return "ABSTAIN"
