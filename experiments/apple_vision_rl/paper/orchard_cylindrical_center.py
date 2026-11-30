"""Recover a calibrated fruit-stem axis from measured multi-view surfaces."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from parked_scene import CAMERA, TCP
from .adaptive_stem_views import MIN_PAIR_M, choose_pair
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .heldout_stem_replay import matched_close, reference
from .joint_stations import read, save
from .stem_axis import STEM_RADIUS_M, stem_in_shell
from .stem_axis_benchmark import load_models, maps
from .stem_match_plan import pose_gap
from .stem_transport import frame_transform, line_at
from .stem_transport_data import input_only, rgbd
from .stem_transport_fit import get_terminal


SCHEMA = "visible-stem-radius-multiview-center-v63"
MAX_SAMPLES = 260
NEIGHBOUR_M = .0042
MIN_X_M, MAX_X_M = -.024,.018


def samples(frame,terminal,seed):
    good = frame["roi"] & np.isfinite(frame["prob"]) & (frame["prob"]>=frame["cutoff"])
    points = frame_transform(frame["xyz"][good],frame["tcp"],frame["base"],terminal["tcp"],terminal["base"])
    if not len(points):
        return np.empty((0,3)),np.zeros(3)
    a,b = np.asarray(seed,float)
    axis = (b-a)/np.linalg.norm(a-b)
    near = np.linalg.norm(np.cross(points-a,axis),axis=1)
    points = points[(near<NEIGHBOUR_M)&(points[:,0]>=MIN_X_M)&(points[:,0]<=MAX_X_M)]
    # Subsample in the physical coordinates rather than by image order to retain both ends.
    order = np.lexsort((points[:,2],points[:,1],points[:,0]))
    selected = order[np.linspace(0,len(order)-1,min(len(order),MAX_SAMPLES),dtype=int)]
    camera = frame_transform(CAMERA,frame["tcp"],frame["base"],terminal["tcp"],terminal["base"])
    return points[selected],camera


def axis_parameters(seed):
    a,b = np.asarray(seed,float)
    if not np.isfinite(seed).all() or abs(b[0]-a[0])<.01:
        raise ValueError("Require a finite independent stem axis through the tool plane")
    hit = line_at(seed,0.)
    return np.r_[1000*hit[1:],(b[1:]-a[1:])/(b[0]-a[0])]


def radial(points,p):
    a = np.r_[0.,p[:2]]
    direction = np.r_[1.,p[2:]]
    direction /= np.linalg.norm(direction)
    delta = points-a
    vectors = delta-(delta@direction)[:,None]*direction
    return vectors,np.linalg.norm(vectors,axis=1)


def solve(groups,seed,radius=STEM_RADIUS_M):
    """Find front-surface-consistent radius fits; do not confuse visible points with centers."""
    if len(groups)<2 or not .001<=radius<=.003:
        raise ValueError("A cylinder needs redundant calibrated observations")
    prior = axis_parameters(seed)
    count = [len(p) for p,_ in groups]
    if min(count)<24 or max(np.ptp(p[:,0]) for p,_ in groups)<.009:
        return dict(valid=False,reason="insufficient measured cylindrical surface",counts=count)
    pts = 1000*np.vstack([a for a,_ in groups])
    cameras = 1000*np.vstack([np.tile(c,(len(a),1)) for a,c in groups])
    weight = np.hstack([np.full(n,math.sqrt(90./n)) for n in count])
    step = np.array([2.4,2.6,.25,.25])

    def error(p):
        v,d = radial(pts,p)
        visible = np.sum(v*(cameras-pts),axis=1)/np.maximum(np.linalg.norm(cameras-pts,axis=1),1e-3)
        back = np.clip(-visible,0.,4.)
        return np.r_[weight*(d-radius*1000.),.7*weight*back,(p-prior)*[.32,.27,5.,5.]]

    f = least_squares(error,prior,bounds=(prior-step,prior+step),loss="soft_l1",f_scale=.30,max_nfev=24)
    vectors,radius_fit = radial(pts,f.x)
    radial_error = np.abs(radius_fit-1000*radius)
    selected = radial_error<.65
    unit = vectors[selected,1:]/np.maximum(radius_fit[selected,None],.001)
    condition = float(np.linalg.eigvalsh(unit.T@unit/len(unit))[0]) if len(unit) else 0.
    per_frame=[]
    start=0
    for n in count:
        per_frame.append(dict(n=n,in_band=int(np.count_nonzero(selected[start:start+n])),
                           median_mm=float(np.median(radial_error[start:start+n]))))
        start+=n
    x = np.array([-.010,.005])
    line = np.column_stack((x,f.x[:2]/1000.+x[:,None]*f.x[2:]))
    valid=(f.success and condition>.035 and all(r["in_band"]>=max(19,.30*r["n"]) for r in per_frame) and
           abs(f.x[0])<=9. and abs(f.x[1]-TCP[2]*1000)<3.0 and np.max(np.abs((f.x-prior)/step))<.985)
    return dict(valid=bool(valid),offset_m=float(f.x[0])*1e-3,axis=line.tolist(),counts=count,
                fit=per_frame,normal_support=condition,change_m=((f.x[:2]-prior[:2])/1000.).tolist(),
                reason=None if valid else "radius, front visibility or view conditioning not supported")


def estimate(fields,late,baseline):
    if not baseline.get("valid") or len(fields)!=2:
        return dict(valid=False,reason="original independent optical witness unavailable")
    a,b = fields
    if (not a["stamp"]<b["stamp"]<late["stamp"]<=a["stamp"]+10_000_000_000 or
            pose_gap(a["tcp"],b["tcp"])[0]<MIN_PAIR_M or
            any(pose_gap(q["base"],late["base"])[0]>.008 for q in fields)):
        return dict(valid=False,reason="no fresh multi-position cylinder evidence")
    groups = [samples(frame,late,baseline["axis"]) for frame in (*fields,late)]
    return solve(groups,baseline["axis"])


def load_fit(path):
    c = read(path)
    require_hashes(c["plan"])
    early = c["heads"][c["selected"]]
    return load_models(early,"cpu"),early["cutoff"],get_terminal(Path(c["late"]))


def mapped(frames,net,cutoff):
    return [f|dict(prob=p,cutoff=cutoff) for f,p in zip(frames,maps(net,"depth_mask",frames,"cpu"),strict=True)]


def audit(folder,fit):
    e = read(folder/"harvest.json")["events"]
    match = unique(e,"task_policy_step",action="CLOSE",guard_state="at_stem",accepted=True)
    advance = unique(e,"paper_stem_mobile_axis",accepted=True)
    a = unique(e,"paper_stem_temporal_anchors")
    early_net,early_cutoff,late_model = fit
    src = [unique(e,"guarded_fresh_anchor_observed",index=i) for i in range(2)]
    paths = [Path(k["frame"]) for k in src]
    f = [rgbd(p) for p in paths]
    rows = mapped([input_only(raw,k["distance_m"]) for raw,k in zip(f,src,strict=True)],early_net,early_cutoff)
    close = matched_close(folder,match)
    captures = [rgbd(Path(advance[k])) for k in ("frame","after_frame")]+[close]
    native,length,_r,files = reference(folder,match["model"])
    active = mapped([input_only(o,None) for o in captures],*late_model)
    result,used=[],fingerprints([folder/"harvest.json",*files,*paths])
    for tag,frame,last in zip(("pre_shift","post_shift","pre_close_image"),captures,active,strict=True):
        receipt = unique(e,"native_optical_joint_sync",frame=frame["path"],accepted=True)
        require_hashes({frame["path"]:receipt["sha256"]})
        used[frame["path"]] = receipt["sha256"]
        base = choose_pair(a["anchors"],last)
        shape = estimate(rows,last,base)
        # Nominal SDF transform is used only for comparing these archived frames.
        target = line_at(stem_in_shell(native,length,last["tcp"],last["base"]),0.)[1]
        result.append(dict(tag=tag,path=frame["path"],nominal_target_m=float(target),surface_mean=base,cylinder=shape))
    return dict(run=str(folder),rows=result,full_task=bool(unique(e,"stem_contacts_confirmed"))),used


def run(fit,folders,output):
    import torch

    torch.set_num_threads(2)
    model = load_fit(fit)
    rows,used=[],fingerprints([Path(__file__),fit])|read(fit)["plan"]
    for p in folders:
        row,files=audit(p,model)
        used |= files
        rows.append(row)
        print(json.dumps(dict(run=str(p),values=[dict(stage=q["tag"],goal=q["nominal_target_m"],
                         old=q["surface_mean"].get("offset_m"),test=q["cylinder"].get("offset_m"),
                         valid=q["cylinder"]["valid"]) for q in row["rows"]])),flush=True)
    require_hashes(used)
    save(output,dict(rows=rows,inputs=used,schema=SCHEMA,
                     scope="Exploratory replay. Nominal SDF evaluation coordinates never input to the fitted cylinder."))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("fit","output"):
        p.add_argument("--"+k,required=True,type=lambda x:Path(x).resolve())
    p.add_argument("--run",action="append",required=True,type=lambda x:Path(x).resolve())
    a = p.parse_args()
    run(a.fit,a.run,a.output)
