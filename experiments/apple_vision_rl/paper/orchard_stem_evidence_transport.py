"""Transport measured side-view points into a fixed grasp frame, without inventing pixels."""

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
from .orchard_branch_view_design import wrist
from .orchard_depth_parallax_policy import project
from .orchard_same_pose_branch_evidence import VERIFIED
from .terminal_view_capture import compose


SCHEMA = "canonical-measured-stem-evidence-transport-v1"
AXIS_RADIUS_M = .006
STEM_HALF_M = .017
PIXEL_MATCH_PX = 3.
DEPTH_MATCH_M = .003
BLOCK_MARGIN_M = .007
VIEWS = ("stay","retreat","oblique_minus","oblique_plus","aimed_minus","aimed_plus")


def read_camera(path):
    with np.load(path,allow_pickle=False) as f:
        base = f["base_in_world"]
        tcp = compose(base,f["tcp_in_base"])
        return base,np.asarray(tcp),f["wrist_depth_m"]


def measured_cloud(view):
    _,tcp,depth = view
    eye,rot = wrist(tcp)
    h,w = depth.shape
    f = .5*w/math.tan(.5*WRIST_FOV)
    row,col = np.indices(depth.shape)
    q = np.isfinite(depth)&(depth>.022)&(depth<.30)&(row>=CROP[0].start)&(row<CROP[0].stop)&(
        col>=CROP[1].start)&(col<CROP[1].stop)
    z = depth[q].astype(float)
    relative = np.c_[z,z*(.5*w-.5-col[q])/f,z*(.5*h-.5-row[q])/f]
    return eye+rot.apply(relative)


def transport(view, reference, commanded_tcp):
    base,ref_tcp,depth = reference
    # Use the registered arm command and the known upright growing convention, not stem truth.
    p = np.asarray(compose(base,commanded_tcp))
    centre = p[:3]+Rotation.from_quat(p[3:]).apply([0.,0.,PREGRASP_DISTANCE])
    cloud = measured_cloud(view)-centre
    roi = (np.abs(cloud[:,2])<=STEM_HALF_M)&(np.square(cloud[:,:2]).sum(axis=1)<=AXIS_RADIUS_M**2)
    eye,rot = wrist(ref_tcp)
    image,z = project(cloud[roi]+centre,eye,rot,depth.shape)
    safe = z>.022
    return image[safe],z[safe]


def target_audit(reference, masked, world_points):
    _,tcp,clean = reference
    _,mask_tcp,blocked = masked
    valid = np.ones(len(world_points),dtype=bool)
    uv,pred_z = project(world_points,*wrist(tcp),clean.shape)
    endpoints,_ = project(world_points,*wrist(mask_tcp),blocked.shape)
    a,b = [np.rint(x).astype(int) for x in (uv,endpoints)]
    for col,row in (a.T,b.T):
        valid &= (col>=CROP[1].start)&(col<CROP[1].stop)&(row>=CROP[0].start)&(row<CROP[0].stop)
    indices = np.flatnonzero(valid)
    observed = clean[a[indices,1],a[indices,0]]
    hidden = blocked[b[indices,1],b[indices,0]]
    # Favour only verified, visible-before rays, then require physical foreground.
    against = np.isfinite(observed)&np.isfinite(hidden)&(observed>.022)&(hidden>.022)&(
              np.abs(observed-pred_z[indices])<=DEPTH_MATCH_M)&(hidden+BLOCK_MARGIN_M<observed)
    indices = indices[against]
    return uv[indices],observed[against]


def recovered(pixels,depth,estimate,range_m):
    if not len(estimate):
        return np.zeros(len(pixels),dtype=bool)
    tree = cKDTree(estimate)
    near = tree.query_ball_point(pixels,PIXEL_MATCH_PX)
    return np.array([bool(indices) and np.any(np.abs(range_m[indices]-d)<=DEPTH_MATCH_M)
                     for indices,d in zip(near,depth,strict=True)],dtype=bool)


def study(source,out):
    doc = read(source)
    signed = doc["inputs"]|fingerprints([source,Path(__file__)])
    require_hashes(signed)
    if doc["schema"]!=VERIFIED:
        raise ValueError("Measured pose-matched controls and side captures are required")
    lock = Path(doc["source"])
    protocol = read(lock)
    geom = {j["tree"]:lock.parent/j["id"]/"measured_geometry.json" for j in protocol["jobs"]}
    matched = {q["tree"] for q in doc["matched"] if q["matched_actual_view"]}
    clean = {r["tree"]:r for r in doc["rows"] if r["profile"]=="clear" and r["tree"] in matched}
    rows = []
    for r in doc["rows"]:
        tree,side = r["tree"],r["profile"]
        if side=="clear" or tree not in clean or set(r["options"])!=set(VIEWS):
            continue
        ref = read_camera(clean[tree]["initial"]["path"])
        masked = read_camera(r["initial"]["path"])
        raw = read(Path(r["record"]))
        fid = read(geom[tree])
        pixels,depth = target_audit(ref,masked,np.asarray(fid["stem_points"]))
        results = {}
        for a in VIEWS:
            labels = []
            support = []
            for frame in r["options"][a]["views"]:
                uv,d = transport(read_camera(frame["path"]),ref,raw["canonical"])
                support.append(len(d))
                labels.append(recovered(pixels,depth,uv,d))
            results[a] = dict(support=support,measured_each=[int(x.sum()) for x in labels],
                              reconstructed_both=int((labels[0]&labels[1]).sum()))
        rows.append(dict(tree=tree,profile=side,rays=len(pixels),expected_side="aimed_"+side,
                         options=results,record=r["record"],reference=clean[tree]["record"]))
    scores = {role:sum(r["options"][r["expected_side"] if role=="side_oracle" else role]["reconstructed_both"]
                       for r in rows) for role in (*VIEWS,"side_oracle")}
    summary = dict(cases=len(rows),trees=len({r["tree"] for r in rows}),auditable_rays=sum(r["rays"] for r in rows),
                   counts=scores)
    save(out,dict(schema=SCHEMA,inputs=signed,rows=rows,summary=summary,
         scope="Pregrasp target-volume projection of measured depth points. Verified fully clear reference and known stem "
               "rays are used ONLY to measure agreement, not to create pixels or command actions. Optical reconstruction "
               "is not a learned action, gripper contact, or a successful task. Registered side choice is an oracle."))
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source","output"):
        p.add_argument("--"+name,required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    study(a.source,a.output)
