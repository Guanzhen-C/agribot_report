"""Build causal visibility labels and inference-only RGB-D geometry descriptors."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from vla_wire import CROP
from .approach_capture import fingerprints, require_hashes
from .chain_sweep import PREGRASP_DISTANCE
from .joint_stations import read, save
from .orchard_branch_view_design import stem_rays, wrist
from .orchard_depth_parallax_policy import foreground, predicted_block, project
from .orchard_evidence_cohort import PARTITIONS, SCHEMA as COHORT
from .orchard_oblique_views import destinations
from .orchard_same_pose_branch_evidence import VERIFIED
from .orchard_stem_evidence_transport import (
    AXIS_RADIUS_M, DEPTH_MATCH_M, STEM_HALF_M, VIEWS, measured_cloud, read_camera,
    recovered, target_audit, transport,
)
from .terminal_view_capture import compose


SCHEMA = "canonical-stem-observability-data-v1"
SCALE = .002
NZ = 17
NR = 3
MIN_RAYS = 8
MIN_PERSISTENCE = .60
PROBE_LIMIT_S = 8.
NFEATURES = 3*NZ*NR+3
NRAW = 3*49+3
NSELECT = 13


def centre(base, command):
    p = np.asarray(compose(base, command), dtype=float)
    return p[:3] + Rotation.from_quat(p[3:]).apply([0., 0., PREGRASP_DISTANCE])


def support(cloud, anchor):
    d = cloud-anchor
    radial = np.linalg.norm(d[:, :2], axis=1)
    near = (radial<AXIS_RADIUS_M)&(d[:, 2]>=-STEM_HALF_M)&(d[:, 2]<STEM_HALF_M)
    iz = np.floor((d[near, 2]+STEM_HALF_M)/SCALE).astype(int).clip(0,NZ-1)
    ir = np.floor(radial[near]/SCALE).astype(int).clip(0,NR-1)
    return np.bincount(iz*NR+ir, minlength=NZ*NR).reshape(NZ, NR)


def pixel_support(view, anchor):
    _,tcp,depth = view
    (uv,), (distance,) = project(np.asarray(anchor)[None,:], *wrist(tcp), depth.shape)
    row,col = np.indices(depth.shape)
    x = (col-uv[0])/8.+3.5
    y = (row-uv[1])/8.+3.5
    q = (x>=0)&(x<7)&(y>=0)&(y<7)&np.isfinite(depth)&(np.abs(depth-distance)<.010)&(depth>.022)
    index = y[q].astype(int)*7+x[q].astype(int)
    return np.bincount(index,minlength=49).reshape(7,7)


def descriptor(views, command):
    if len(views)!=2:
        raise ValueError("The evidence readout requires two actual RGB-D captures")

    def summarize(a,b):
        common = np.minimum(a,b)
        return np.r_[np.log1p(common.ravel()),np.log1p(np.maximum(a,b).ravel()),
                    np.log1p(np.abs(a-b).ravel()),np.log1p(min(a.sum(),b.sum())),
                    np.log1p(max(a.sum(),b.sum())),float(np.mean(common>0))].astype(np.float32)

    canonical, pixel = [], []
    for v in views:
        anchor = centre(v[0], command)
        canonical.append(support(measured_cloud(v), anchor))
        pixel.append(pixel_support(v, anchor))
    line = np.minimum(*canonical)[:, :2].sum(axis=1)>0
    return dict(canonical=summarize(*canonical).tolist(), unregistered=summarize(*pixel).tolist(),
                shared_inner_bins=int(line.sum()), shared_inner_centre=int(line[5:12].sum()))


def initial_state(view, actual_in_base, command):
    base, tcp, depth = view
    anchor = centre(base,command)
    axis = stem_rays(anchor-np.array([0.,0.,.020]),Rotation.identity(),.043)
    near = foreground(depth,tcp,anchor)
    rows = {}
    for label,pose in destinations(actual_in_base).items():
        target = np.asarray(compose(base,pose))
        occlusion = predicted_block(near,axis,target,depth.shape)
        local = Rotation.from_quat(tcp[3:]).inv().apply(target[:3]-tcp[:3])
        rows[label] = (occlusion,local)
    inner = support(measured_cloud(view),anchor)
    if len(near):
        d = wrist(tcp)[1].inv().apply(near-anchor)
        stats = np.r_[np.median(d,axis=0),np.quantile(d[:,1],[.25,.75])]
    else:
        stats = np.zeros(5)
    return rows, np.r_[math.log1p(len(near)),np.clip(stats/.05,-4.,4.),math.log1p(inner.sum())]


def action_features(frame,actual,command,plans):
    options, state = initial_state(frame,actual,command)
    targets = destinations(actual)
    result = {}
    for name,(occlusion,local) in options.items():
        if name in plans:
            # Exclude the spent time and the later model outputs from policy input.
            angle = (Rotation.from_quat(actual[3:]).inv()*Rotation.from_quat(targets[name][3:])).magnitude()
            x = np.r_[state,occlusion,local[:2]/.03,local[2]/.03,angle/.15,plans[name]/PROBE_LIMIT_S]
            result[name] = dict(x=x.tolist(),projected=float(occlusion),planned_s=plans[name])
    return result


def clean_stem_pixels(ref, points):
    _,tcp,depth = ref
    uv, distance = project(points,*wrist(tcp),depth.shape)
    xy = np.rint(uv).astype(int)
    q = ((xy[:,0]>=CROP[1].start)&(xy[:,0]<CROP[1].stop)&(xy[:,1]>=CROP[0].start)&
         (xy[:,1]<CROP[0].stop)&(distance>.022))
    idx = np.flatnonzero(q)
    d = depth[xy[idx,1],xy[idx,0]]
    seen = np.isfinite(d)&(np.abs(d-distance[idx])<=DEPTH_MATCH_M)
    return uv[idx[seen]], d[seen]


def annotate(views, ref, rays, hidden, command):
    masks, reclaimed = [], []
    for view in views:
        uv,dist = transport(view,ref,command)
        masks.append(recovered(*rays,uv,dist))
        reclaimed.append(recovered(*hidden,uv,dist))
    common = int((masks[0]&masks[1]).sum())
    fraction = common/len(rays[0])
    return dict(persistent=common, fraction=fraction, visible=fraction>=MIN_PERSISTENCE,
                hidden_recovered=int((reclaimed[0]&reclaimed[1]).sum()))


def materialize(split, sources, fold, out):
    enrollment = read(split)
    if enrollment["schema"]!=COHORT or fold not in PARTITIONS:
        raise ValueError("Use the locked tree cohort")
    allowed = set(enrollment["partitions"][fold])
    signed = enrollment["inputs"]|fingerprints([split,Path(__file__)])
    result, excluded = [], []
    actual_trees = set()
    for source in sources:
        dataset = read(source)
        if dataset["schema"]!=VERIFIED or (source!=Path(enrollment["prior"]) and
                                              dataset["source"]!=enrollment["acquire"]):
            raise ValueError("Unregistered data source or acquisition protocol")
        root = Path(dataset["source"])
        jobs = {j["tree"]:j for j in read(root)["jobs"] if j["tree"] in allowed}
        if jobs.keys() & actual_trees:
            raise ValueError("A tree cannot be included twice")
        actual_trees.update(jobs)
        matched = {q["tree"] for q in dataset["matched"] if q["matched_actual_view"]}
        profiles = [r for r in dataset["rows"] if r["tree"] in jobs]
        for tree,j in jobs.items():
            if tree not in matched:
                excluded.append(dict(tree=tree,reason="unmatched_actual_stage"))
                continue
            rows = [r for r in profiles if r["tree"]==tree]
            geom = root.parent/j["id"]/"measured_geometry.json"
            ref_row, = [r for r in rows if r["profile"]=="clear"]
            frames = [r["initial"]["path"] for r in rows]
            frames += [v["path"] for r in rows for a in r["options"].values() for v in a["views"]]
            consumed = [str(geom),str(root),*[r["record"] for r in rows],*frames]
            signed |= {k:dataset["inputs"][k] for k in consumed}
            require_hashes({k:signed[k] for k in consumed})
            ref = read_camera(ref_row["initial"]["path"])
            points = np.asarray(read(geom)["stem_points"])
            clean = clean_stem_pixels(ref,points)
            if len(clean[0])<MIN_RAYS:
                excluded.append(dict(tree=tree,reason="insufficient_clean_reference",rays=len(clean[0])))
                continue
            for r in rows:
                rec = read(Path(r["record"]))
                first = read_camera(r["initial"]["path"])
                with np.load(r["initial"]["path"],allow_pickle=False) as f:
                    actual = f["tcp_in_base"]
                observed = {a:q for a,q in r["options"].items() if len(q["views"])==2}
                plan = action_features(first,actual,rec["canonical"],{a:q["planned_s"] for a,q in observed.items()})
                hidden = target_audit(ref,first,points)
                options = {}
                for a in VIEWS:
                    if a not in observed:
                        continue
                    q = observed[a]
                    pair = [read_camera(v["path"]) for v in q["views"]]
                    options[a] = (annotate(pair,ref,clean,hidden,rec["canonical"]) |
                                  descriptor(pair,rec["canonical"]) | plan[a] |
                                  dict(s=float(q["seconds"]),native=q["accepted"],paths=[v["path"] for v in q["views"]]))
                result.append(dict(tree=tree,layout=r["layout"],profile=r["profile"],
                                   first=r["initial"]["path"],reference=ref_row["initial"]["path"],
                                   trigger=r["native_trigger"],record=r["record"],
                                   visible_rays=len(clean[0]),hidden_rays=len(hidden[0]),options=options))
    if actual_trees!=allowed:
        raise ValueError(f"Incomplete frozen cohort: {allowed-actual_trees}")
    save(out,dict(schema=SCHEMA,fold=fold,split=str(split),inputs=signed,rows=result,excluded=excluded,
         scope="Ground truth rays and matched clear references are label/evaluation only. Two repeats from one "
               "checked view, not two triangulation viewpoints. Optical visibility, not contact authorization."))
    print(json.dumps(dict(fold=fold,contexts=len(result),trees=len({r['tree'] for r in result}),excluded=excluded,
         labels=Counter(str(q['visible']) for r in result for q in r['options'].values()))),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split",required=True,type=Path)
    p.add_argument("--sources",required=True,type=Path,nargs="+")
    p.add_argument("--fold",required=True,choices=PARTITIONS)
    p.add_argument("--output",required=True,type=Path)
    a = p.parse_args()
    materialize(a.split,a.sources,a.fold,a.output)
