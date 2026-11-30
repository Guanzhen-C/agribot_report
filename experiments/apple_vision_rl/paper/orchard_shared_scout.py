"""Measure two-anchor routes with a shared, early obstruction-revealing view."""

import argparse
from collections import Counter
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from parked_scene import WRIST_FOV
from vla_wire import CROP
from . import orchard_matched_fixture_capture as capture
from .adaptive_stem_views import MIN_PAIR_M
from .approach_capture import fingerprints, require_hashes
from .collect import simulation_slot
from .joint_stations import read, save
from .orchard_branch_view_design import cylinder_hits, stem_rays, wrist
from .orchard_depth_parallax_policy import project
from .orchard_fixture_feasibility import SIDES, frame_pose
from .orchard_matched_fixture_audit import AUDIT
from .orchard_matched_fixture_reissue import REVISION, install
from .orchard_stem_evidence_transport import read_camera
from .stem_match_plan import pose_gap
from .terminal_view_capture import compose


SCHEMA = "causal-first-anchor-amortized-scout-v76"
NEAR = .020
WITNESS_M = .0003
MIN_OPTICAL_FOREGROUND_M = .004
MIN_DESIGN_GAP = MIN_PAIR_M+.001
SCOUT_RANGE = (.019,.086)


def shifted(origin, xyz, spin):
    rot = Rotation.from_quat(origin[3:])
    p = np.asarray(origin[:3])+rot.apply(xyz)
    return [*p.tolist(),*(rot*Rotation.from_rotvec(spin)).as_quat().tolist()]


def shape(placement):
    return (np.asarray(placement["pose"][:3]),Rotation.from_quat(placement["pose"][3:]).apply([0.,0.,1.]),
            placement["radius_m"],placement["length_m"]*.5)


def surface(placement):
    c,q,r,half = shape(placement)
    rot = Rotation.from_quat(placement["pose"][3:])
    angle = np.arange(24)*np.pi/12.
    around = np.c_[r*np.cos(angle),r*np.sin(angle),np.zeros(len(angle))]
    base = np.vstack([around+[0.,0.,z] for z in np.linspace(-half,half,7)])
    return c+rot.apply(base)


def measured_fixture(clean, image, placement):
    _,tcp,depth = image
    eye,look = wrist(tcp)
    h,w = depth.shape
    f = .5*w/math.tan(.5*WRIST_FOV)
    rows,cols = np.nonzero(np.isfinite(depth)&(depth>NEAR)&(depth<.4))
    meters = depth[rows,cols]
    q = look.apply(np.c_[meters,meters*(.5*w-.5-cols)/f,meters*(.5*h-.5-rows)/f])+eye
    centre,axis,radius,half = shape(placement)
    diff = q-centre
    a = diff@axis
    dist = np.linalg.norm(diff-a[:,None]*axis,axis=1)
    inside = (np.abs(a)<=half+WITNESS_M)&(dist<=radius+WITNESS_M)
    occluded = ~np.isfinite(clean[2][rows,cols]) | (clean[2][rows,cols]>meters+MIN_OPTICAL_FOREGROUND_M)
    hit = inside&occluded
    same = ((cols>=CROP[1].start)&(cols<CROP[1].stop)&(rows>=CROP[0].start)&(rows<CROP[0].stop))
    return dict(measured_fixture_pixels=int(hit.sum()),model_crop_pixels=int((hit&same).sum()),
                all_at_fixture=int(inside.sum()),eye_depth_center_m=float(look.inv().apply(centre-eye)[0]),
                front_depth_range_m=[float(x) for x in np.quantile(meters[hit],[0.,1.])] if hit.any() else None)


def predicted_score(scout, term, aims, rays, volume, shape_hw):
    s = np.asarray(scout)
    r = Rotation.from_quat(s[3:])
    d = r.inv().apply(np.subtract(term[:3],s[:3]))[2]
    separation = min(math.dist(s[:3],a[:3]) for a in aims)
    eye,look = wrist(s)
    h,w = shape_hw
    picture,dep = project(rays,eye,look,shape_hw)
    field = (dep>.023)&(picture[:,0]>=CROP[1].start)&(picture[:,0]<CROP[1].stop)&(
             picture[:,1]>=CROP[0].start)&(picture[:,1]<CROP[0].stop)
    sides = []
    for p in volume:
        c,q,rad,half = shape(p)
        a,b = project(surface(p),eye,look,shape_hw)
        on = (b>.023)&(a[:,0]>=2)&(a[:,0]<w-2)&(a[:,1]>=2)&(a[:,1]<h-2)
        blocked = cylinder_hits(eye,rays,c[None,:],q[None,:],np.array([rad]),np.array([half]))[0]
        sides.append(dict(full_sensor_points=int(on.sum()),added_blocked_stem_sample_fraction=float((blocked&field).mean())))
    okay = (SCOUT_RANGE[0]<=d<=SCOUT_RANGE[1] and separation>=MIN_DESIGN_GAP and field.mean()>=.75 and
            all(x["full_sensor_points"]>=12 and x["added_blocked_stem_sample_fraction"]<=.15 for x in sides))
    return dict(geometry_admitted=bool(okay),stand_off_m=float(d),minimum_anchor_separation_m=separation,
                stem_in_calibrated_crop=float(field.mean()),fixture_predictions=sides)


def scout_bank(train, cases):
    settings = []
    for back,x,pitch in itertools.product((.023,.025,.027),(.0,.006,-.006,.010,-.010),(.0,.07,-.07,.12,-.12)):
        xyz,spin = [x,0.,-back],[0.,pitch,0.]
        proofs = {}
        for case in train:
            ctx = cases[case["tree"]]
            q = shifted(ctx["origin"],xyz,spin)
            proofs[str(case["tree"])] = predicted_score(q,ctx["term"],ctx["aims"],ctx["rays"],ctx["volume"],
                                                       shape_hw=ctx["image_shape"])
        okay = all(p["geometry_admitted"] for p in proofs.values())
        score = min(v["full_sensor_points"] for p in proofs.values() for v in p["fixture_predictions"])
        settings.append(dict(xyz=xyz,spin=spin,training_predictions=proofs,admitted=okay,min_projected_points=score))
    legal = [r for r in settings if r["admitted"]]
    selected = max(legal,key=lambda v:(v["min_projected_points"],-abs(v["xyz"][2]),-abs(v["spin"][1]),
                                      -abs(v["xyz"][0]))) if legal else None
    return selected,settings


def freeze(previous, verified, root):
    prior = previous/"protocol.json"
    cfg = read(prior)
    audited = read(verified)
    if cfg.get("revision")!=REVISION or audited["schema"]!=AUDIT:
        raise ValueError("Use the original signed physical two-side acquisitions")
    files = [prior,verified,Path(__file__),Path(capture.__file__)]
    signed = cfg["inputs"]|audited["inputs"]|fingerprints(files)
    require_hashes(signed)
    cases = [c for c in audited["cases"] if c["qualification"]=="qualified"]
    by_tree = {j["job"]["tree"]:j for j in cfg["jobs"]}
    enrolled, init = {},[]
    for case in cases:
        tree = case["tree"]
        spec = case["actual_setup"]
        b = spec["base"]
        ref = case["conditions"]["natural"]
        clean = read_camera(Path(ref["initial"]))
        branches = [by_tree[tree]["profiles"][name] for name in SIDES]
        aims = [frame_pose(Path(ref["options"][r]["frames"]["first"]["path"]))[0] for r in SIDES]
        rays = stem_rays(spec["stem_pose"][:3],Rotation.from_quat(spec["stem_pose"][3:]),spec["stem_length_m"])
        enrolled[tree] = dict(origin=compose(b,spec["origin"]),term=compose(b,spec["terminal"]),
                aims=[compose(base,tcp) for tcp,base in aims],image_shape=clean[2].shape,rays=rays,volume=branches)
        for name,p in zip(SIDES,branches,strict=True):
            image = read_camera(Path(case["conditions"][name]["initial"]))
            gap = pose_gap(clean[1],image[1])
            if gap[0]>.0015 or gap[1]>.012:
                raise ValueError("Initial images were not captured from a matched camera")
            init.append(dict(tree=tree,split=case["split"],condition=name,matched_tool_gap_m=gap[0],
                              **measured_fixture(clean,image,p)))
    train = [r for r in cases if r["split"]=="train"]
    if len(train)<2:
        raise ValueError("Do not nominate the new motion on the test trees")
    chosen, bank = scout_bank(train,enrolled)
    root.mkdir(parents=True,exist_ok=False)
    save(root/"geometry.json",dict(initial_depth=init,selected=chosen,candidate_grid=bank))
    if chosen is None:
        raise RuntimeError("No predicted common view within the inherited optical limits")
    signed |= fingerprints([root/"geometry.json"])
    save(root/"protocol.json",cfg|dict(inputs=signed,scout_schema=SCHEMA,scout=dict(xyz=chosen["xyz"],spin=chosen["spin"]),
         source_capture=str(previous),common_use="Replace a side-specific anchor, not an additional exposure. "
                     "Require the same matched terminal, physical verification and 8 s deadline."))
    print(json.dumps(dict(chosen=chosen,baseline_fixture_visible=sum(r["measured_fixture_pixels"]>0 for r in init),
                          conditions=len(init),admitted=len([x for x in bank if x["admitted"]]))),flush=True)


def worker(root,number,out):
    cfg = read(root/"protocol.json")
    if cfg.get("scout_schema")!=SCHEMA:
        raise ValueError("The relative scout motion was not registered")
    route,install_old = capture.route,capture.install

    def fork(arm,pick,tree,goals,at,out,stamp):
        # The old first side pose is now the second anchor. Its independently planned route is not spliced.
        q = shifted(goals[-1],cfg["scout"]["xyz"],cfg["scout"]["spin"])
        if math.dist(q[:3],goals[0][:3])<MIN_PAIR_M:
            raise RuntimeError("Actual requested anchor centers are too close")
        return route(arm,pick,tree,[q,goals[0],*goals[2:]],at,out,stamp)

    capture.route,capture.install = fork,install
    try:
        capture.worker(root,number,out)
    finally:
        capture.route,capture.install = route,install_old


def record(root,limit):
    capture.isolated()
    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    with simulation_slot():
        jobs=[x for x in cfg["jobs"] if x["qualification"]=="qualified" and
              not (root/(x["job"]["id"]+".json")).exists()]
        jobs.sort(key=lambda x:(x["job"]["split"]!="train",x["job"]["tree"]))
        for info in jobs[:limit]:
            job = info["job"]
            out = root/job["id"]
            args = [sys.executable,"-m",__spec__.name,"worker","--root",str(root),"--tree",str(job["tree"]),
                    "--output",str(out)]
            with out.with_suffix(".log").open("x") as stream:
                proc=subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,check=False,
                                    env=dict(os.environ,ROS_LOG_DIR=str(root/"ros")))
            files = [f for f in out.rglob("*") if f.is_file() and f.suffix in (".json",".npz",".sdf",".jsonl")]
            save(out.with_suffix(".json"),dict(job=job,process_exit=proc.returncode,inputs=fingerprints(files)))
            print(json.dumps(dict(tree=job["tree"],process_exit=proc.returncode)),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","record","worker"))
    for name in ("root","previous","verified","output"):
        parser.add_argument("--"+name,required=name=="root",type=lambda s:Path(s).resolve())
    parser.add_argument("--tree",type=int)
    parser.add_argument("--limit",type=int,default=100)
    a = parser.parse_args()
    if a.command=="freeze":
        freeze(a.previous,a.verified,a.root)
    elif a.command=="record":
        record(a.root,a.limit)
    else:
        worker(a.root,a.tree,a.output)
