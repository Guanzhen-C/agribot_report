"""Estimate signed stem offset using only the measured wrist image and calibration."""

import numpy as np

from parked_scene import TCP
from .stem_match_observe import camera_points


STRIPS_M = ((-.026,-.022),(-.022,-.018),(-.018,-.014),(-.014,-.010))
DEADBAND_M = .0015
MAX_SHIFT_M = .005
MIN_IMPROVEMENT_M = .0006
CORRECTION_GAIN = .8


def estimate(rgb, depth):
    if rgb.shape != (480,640,3):
        raise ValueError("Expected the native matched wrist RGB image")
    ranges = depth[::2,::2]
    support = np.isfinite(ranges)&(ranges>.024)&(ranges<.22)
    points = camera_points(depth)
    r,g,b = rgb[::2,::2][support].astype(float).T
    x,y,z = points.T
    # Reject the pale gripper and near-black, low-confidence depth surfaces.
    visible = (r>36.)&(g>.67*r)&(g<.85*r)&(b<.58*g)&(np.abs(y)<.010)&(np.abs(z-TCP[2])<.022)
    observations = []
    for lower,upper in STRIPS_M:
        eligible = visible&(x>=lower)&(x<upper)
        hits = int(eligible.sum())
        if hits<20:
            continue
        observations.append([float(np.median(x[eligible])),float(np.median(y[eligible])),hits])
    if len(observations)<3:
        return dict(valid=False,reason="missing stem-colored depth support",strips=observations)
    centres = np.array(observations)
    if np.ptp(centres[:,0])<.0055:
        return dict(valid=False,reason="insufficient axial support",strips=observations)
    slope,centre = np.polyfit(centres[:,0],centres[:,1],1)
    error = float(np.max(np.abs(centres[:,1]-centre-slope*centres[:,0])))
    valid = bool(abs(slope)<=.55 and abs(centre)<=.008 and error<=.0012)
    return dict(valid=valid,offset_m=float(centre),slope=float(slope),residual_m=error,strips=observations,
                reason=None if valid else "inconsistent visible centreline")


def proposed_shift(measured):
    if not measured["valid"]:
        return None
    offset = measured["offset_m"]
    return 0. if abs(offset)<DEADBAND_M else float(np.clip(CORRECTION_GAIN*offset,-MAX_SHIFT_M,MAX_SHIFT_M))
