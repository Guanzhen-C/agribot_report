"""Estimate foreground persistence after a checked wrist view from its first depth image."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from parked_scene import WRIST_FOV
from vla_wire import CROP
from .approach_capture import fingerprints, require_hashes
from .chain_sweep import PREGRASP_DISTANCE
from .joint_stations import read, save
from .orchard_branch_view_design import stem_rays, wrist
from .orchard_oblique_views import MENU, destinations
from .orchard_same_pose_branch_evidence import VERIFIED


SCHEMA = "single-depth-obstruction-reprojection-v1"
FOREGROUND_MARGIN_M = .008
ROI_PX = 96.
SPLAT_PX = 4.
MIN_POINTS = 18
TIME_PRICE = .055


def project(points,eye,rot,shape):
    h,w = shape
    basis = rot.inv().apply(np.asarray(points)-eye)
    f = .5*w/math.tan(.5*WRIST_FOV)
    z = basis[:,0]
    x = .5*w-.5-f*basis[:,1]/np.maximum(z,.01)
    y = .5*h-.5-f*basis[:,2]/np.maximum(z,.01)
    return np.c_[x,y],z


def foreground(depth,tcp,anchor):
    """Use observed range points only, not hidden depths guessed behind the near side."""
    eye,rot = wrist(tcp)
    p,z = project(np.asarray(anchor)[None,:],eye,rot,depth.shape)
    h,w = depth.shape
    f = .5*w/math.tan(.5*WRIST_FOV)
    row,col = np.indices(depth.shape)
    roi = ((np.abs(col-p[0,0])<=ROI_PX)&(np.abs(row-p[0,1])<=ROI_PX)&
           (depth>.023)&(depth<z[0]-FOREGROUND_MARGIN_M)&np.isfinite(depth))
    # Thin, perspective-scaled foreground silhouettes are preserved instead of
    # averaging a closer surface into an apparent stem-depth pixel.
    z = depth[roi].astype(float)
    uv1 = np.c_[z,z*(.5*w-.5-col[roi])/f,z*(.5*h-.5-row[roi])/f]
    return eye+rot.apply(uv1)


def predicted_block(fore,stem,tcp,shape):
    eye,rot = wrist(np.asarray(tcp))
    c,z = project(fore,eye,rot,shape)
    b,w = project(stem,eye,rot,shape)
    valid = (w>.025)&(b[:,0]>=CROP[1].start)&(b[:,0]<CROP[1].stop)&(
        b[:,1]>=CROP[0].start)&(b[:,1]<CROP[0].stop)
    ok = z>.022
    if not valid.any():
        return 1.
    if not ok.any():
        return 0.
    tree = cKDTree(c[ok])
    idx = tree.query_ball_point(b[valid],SPLAT_PX)
    nearer = z[ok]
    return float(np.mean([bool(i) and (nearer[i]<v-FOREGROUND_MARGIN_M).any()
                          for i,v in zip(idx,w[valid],strict=True)]))


def forecast(image,canonical):
    """The anchor is the commanded pregrasp geometry, not the simulator fruit pose."""
    base_tracked = np.asarray(canonical,dtype=float)
    with np.load(image,allow_pickle=False) as frame:
        depth = frame["wrist_depth_m"]
        actual = frame["tcp_in_base"]
        body = Rotation.from_quat(frame["base_in_world"][3:])
    # Look at a short nominal vertical segment around the prior checked grasp centre.
    grasp = base_tracked[:3]+Rotation.from_quat(base_tracked[3:]).apply([0.,0.,PREGRASP_DISTANCE])
    stem = stem_rays(grasp-body.inv().apply([0.,0.,.020]),body.inv(),.043)
    near = foreground(depth,actual,grasp)
    block = {a:predicted_block(near,stem,q,depth.shape) for a,q in destinations(actual).items()}
    return dict(projected_foreground=len(near),blocked=block)


def study(source,out):
    doc = read(source)
    signed = doc["inputs"]|fingerprints([source,Path(__file__)])
    require_hashes(signed)
    if doc["schema"]!=VERIFIED:
        raise ValueError("Requires the same-state physical arm tests and immutable views")
    rows = []
    for r in doc["rows"]:
        if set(r["outcomes"])!=set(MENU) or r["profile"]=="clear":
            continue
        raw = read(Path(r["record"]))
        first = forecast(r["initial"]["path"],raw["canonical"])
        if first["projected_foreground"]<MIN_POINTS:
            predicted = "retreat"
        else:
            predicted = max(MENU,key=lambda k:(1.-first["blocked"][k]-
                                    TIME_PRICE*r["options"][k]["planned_s"],-MENU.index(k)))
        actual = {a:float(np.mean([v["observed_fraction"] for v in o]))
                  for a,o in r["view_depth"].items() if all(v["observed_fraction"] is not None for v in o)}
        expected = "aimed_"+r["profile"]
        rows.append(dict(tree=r["tree"],profile=r["profile"],first=first,estimated_action=predicted,
           geometric_registered_side=expected,actual_obstruction=actual,
           native_trigger=r.get("native_trigger"),source=r["record"],
           approvals={a:r["outcomes"][a] for a in set((predicted,"retreat",expected))},
           selected_foreground=actual.get(predicted),fixed_foreground=actual.get("retreat")))
    measurable = [r for r in rows if r["selected_foreground"] is not None and r["fixed_foreground"] is not None]
    metrics = dict(cases=len(rows),trees=len({r["tree"] for r in rows}),choices=Counter(r["estimated_action"] for r in rows),
                   predicted_approved=sum(r["approvals"][r["estimated_action"]] for r in rows),
                   fixed_approved=sum(r["approvals"]["retreat"] for r in rows),matched_depth_cases=len(measurable),
                   selected_foreground=None if not measurable else float(np.mean([r["selected_foreground"] for r in measurable])),
                   fixed_foreground=None if not measurable else float(np.mean([r["fixed_foreground"] for r in measurable])))
    save(out,dict(schema=SCHEMA,inputs=signed,metrics=metrics,rows=rows,
         scope="First-wrist-depth and registered controller pose only, no branch model or future inputs. "
               "Offline coverage and native action comparison, not runtime motion, not learned RL."))
    print(json.dumps(metrics),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    study(a.source,a.output)
