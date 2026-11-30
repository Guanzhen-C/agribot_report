"""Register matched woody occlusion challenges from geometry, without VLA votes."""

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from parked_scene import CAMERA, TCP, wrist_orientation_in_shell
from .approach_capture import fingerprints, require_hashes
from .joint_stations import digest, read, save
from .orchard_oblique_views import MENU, destinations
from .orchard_pose_conditioned_capture import SCHEMA as PREVIOUS, origin_at
from .terminal_view_capture import compose
from .wood_visibility import WoodVisibility


SCHEMA = "branch-stem-ray-registered-challenge-v1"
SEED = 2026112150
DESIGN_ADVANCE_M = .016
SIDE = ("minus", "plus")
RAY_DEPTHS = 8
RAY_RADIUS_M = .0018
MIN_BASELINE = .32
MIN_CONTRAST = .30
MAX_CLEAR = .22
AXIS_CLEARANCE_M = .021
MAX_PILOT_TREES = 4


def wrist(tcp):
    r = Rotation.from_quat(tcp[3:])
    return tcp[:3]+r.apply(CAMERA-TCP), r*wrist_orientation_in_shell()


def stem_rays(socket, attitude, length):
    sides = np.array([[0.,0.],[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])*RAY_RADIUS_M
    points = np.array([[x,y,z] for z in np.linspace(.010,min(.037,length-.004),RAY_DEPTHS)
                       for x,y in sides])
    return np.asarray(socket)+attitude.apply(points)


def cylinder_hits(eye, points, centers, axes, radius, half):
    """Segment intersection against the actual finite capped cylinder."""
    d = points-eye
    oc = eye-centers
    parallel = axes@d.T
    origin_axis = (oc*axes).sum(axis=1)[:,None]
    dv = d[None,:,:]-parallel[:,:,None]*axes[:,None,:]
    ov = oc-origin_axis*axes
    a = np.square(dv).sum(axis=2)
    b = np.einsum("nri,ni->nr",dv,ov)
    c = np.square(ov).sum(axis=1)[:,None]-np.square(radius[:,None])
    det = b*b-a*c
    sqrt = np.sqrt(np.maximum(det,0.))
    good = (a>1e-14)&(det>=0.)
    range_m = np.linalg.norm(d,axis=1)[None,:]

    def usable(t):
        return (t>.022/range_m)&(t<1.-.002/range_m)

    wall = np.zeros(det.shape,dtype=bool)
    for sign in (-1.,1.):
        t = np.divide(-b+sign*sqrt,a,out=np.zeros_like(det),where=good)
        wall |= good & usable(t) & (np.abs(origin_axis+t*parallel)<=half[:,None])
        cap = np.divide(sign*half[:,None]-origin_axis,parallel,where=np.abs(parallel)>1e-10,
                        out=np.zeros_like(parallel))
        delta = ov[:,None,:]+cap[:,:,None]*dv
        wall |= usable(cap) & (np.square(delta).sum(axis=2)<=np.square(radius[:,None]))
    return wall


def rotation(axis):
    z = np.asarray(axis)
    z /= np.linalg.norm(z)
    x = np.cross([0.,0.,1.] if abs(z[2])<.85 else [1.,0.,0.],z)
    x /= np.linalg.norm(x)
    return Rotation.from_matrix(np.column_stack((x,np.cross(z,x),z)))


def physical_clearance(canonical, goals, centers, axes, radii, half):
    # Deliberately conservative negative tool-X clearance, including the proposed endpoint moves.
    # This only screens proposals; the exact MoveIt and Gazebo colliders still decide feasibility.
    bounds = []
    for g in [canonical,*goals.values()]:
        n = Rotation.from_quat(g[3:]).apply([1.,0.,0.])
        bounds.append(-((centers-g[:3])@n)-half*np.abs(axes@n)-radii)
    return np.stack(bounds).min(axis=0)


def design(canonical, points, wood):
    origin = origin_at(canonical,DESIGN_ADVANCE_M)
    poses = {k:np.asarray(v) for k,v in destinations(origin).items()}
    eyes = {k:wrist(p)[0] for k,p in poses.items()}
    native = {k:wood.occluded(x,points) for k,x in eyes.items()}
    eye,look = wrist(origin)
    focus = points.mean(axis=0)
    grid = np.array(list(itertools.product((.24,.32,.40,.48,.56),np.linspace(-.009,.009,9),
                         (-.007,0.,.007),(0.,.52,1.05,1.57,2.09,2.61),(.0028,.0045),(.014,.022))))
    t,h,v,angle,radius,half = grid.T
    centers = eye+t[:,None]*(focus-eye)+look.apply(np.c_[t*0,h,v])
    axis = look.apply(np.c_[angle*0,np.sin(angle),np.cos(angle)])
    clearance = physical_clearance(canonical,poses,centers,axis,radius,half)
    ok = clearance>=AXIS_CLEARANCE_M
    centers,axis,radius,half,clearance = (a[ok] for a in (centers,axis,radius,half,clearance))
    if not len(centers):
        return dict(native={k:float(v.mean()) for k,v in native.items()},proposals={},candidates=0)
    effect = {k:((~native[k])&(cylinder_hits(p,points,centers,axis,radius,half))).mean(axis=1)
              for k,p in eyes.items()}
    base = np.minimum(effect["stay"],effect["retreat"])
    proposals = {}
    for side,opp in (("minus","plus"),("plus","minus")):
        u,w = "aimed_"+side,"aimed_"+opp
        contrast = np.minimum(base,effect[w])-effect[u]
        keep = np.flatnonzero((base>=MIN_BASELINE)&(contrast>=MIN_CONTRAST)&(effect[u]<=MAX_CLEAR))
        if len(keep):
            i = max(keep,key=lambda i:(contrast[i],base[i],clearance[i],-i))
            q = rotation(axis[i].copy())
            proposals[side] = dict(allowed_side=side,pose=[*centers[i],*q.as_quat()],
                 radius_m=float(radius[i]),length_m=float(2*half[i]),axis_clearance_m=float(clearance[i]),
                 predicted_added={k:float(v[i]) for k,v in effect.items()},contrast=float(contrast[i]))
    return dict(native={k:float(v.mean()) for k,v in native.items()},proposals=proposals,candidates=len(centers))


def run(prior, root):
    p = prior/"capture"/"protocol.json"
    old = read(p)
    if old["schema"]!=PREVIOUS:
        raise ValueError("Use original measured stage and camera geometry")
    signed = old["inputs"]|fingerprints([p,Path(__file__),Path(__file__).with_name("wood_visibility.py")])
    require_hashes(signed)
    cats, rows = {}, []
    for job in old["jobs"]:
        i = next(c["index"] for c in job["contexts"] if c["advance_m"]==0.)
        record = prior/"capture"/job["id"]/f"context_{i:02d}"/"record.json"
        if not record.is_file() or "initial" not in read(record):
            rows.append(dict(job=job,status="no_measured_pose"))
            continue
        data = read(record)
        image = Path(data["initial"]["path"])
        require_hashes({str(image):data["initial"]["sha256"]})
        signed |= fingerprints([record,image])
        book = Path(job["catalogue"])
        if book not in cats:
            cat = read(book)
            wc = Path(cat["wood_cache"])
            wood = read(wc)
            signed |= fingerprints([book,wc])
            mesh = WoodVisibility(np.asarray(wood["vertices_in_world"])[np.asarray(wood["triangles"])])
            cats[book] = {r["site"]:r for r in cat["sites"]},mesh
        items,mesh = cats[book]
        target = items[job["site"]]
        with np.load(image,allow_pickle=False) as raw:
            xyz,body = raw["tcp_in_base"].tolist(),raw["base_in_world"].tolist()
        canonical = np.asarray(compose(body,xyz))
        stem = stem_rays(data["socket_world"],Rotation.from_euler("xyz",target["socket_pose"][3:]),target["stem_m"])
        row = design(canonical,stem,mesh)
        row.update(job=job,status="paired" if set(row["proposals"])==set(SIDE) else
                   "one_sided" if row["proposals"] else "no_differential_fixture",
                   record=str(record),canonical_world=canonical.tolist(),stem_points=stem.tolist(),
                   source_frame=str(image))
        rows.append(row)
    # Fixed within-layout ordering; no action result enters enrollment.
    chosen = []
    for layout in sorted({j["layout"] for j in old["jobs"]}):
        eligible = [r for r in rows if r["job"]["layout"]==layout and r["status"]=="paired"]
        eligible.sort(key=lambda r:digest(SEED,layout,r["job"]["tree"]))
        chosen.extend(r["job"]["tree"] for r in eligible[:MAX_PILOT_TREES//2])
    root.mkdir(parents=True,exist_ok=False)
    save(root/"design.json",dict(schema=SCHEMA,rows=rows,pilot=chosen,advance_m=DESIGN_ADVANCE_M,inputs=signed,
         thresholds=dict(min_baseline=MIN_BASELINE,min_side_contrast=MIN_CONTRAST,max_candidate_block=MAX_CLEAR,
                         tool_x_clearance=AXIS_CLEARANCE_M),
         scope="Identical native tree and measured view. A local woody fixture is a controlled perturbation, "
         "not proof of natural occlusion prevalence or of obstacle clearance. No VLA results used for enrollment."))
    print(json.dumps(dict(status=Counter(r["status"] for r in rows),
                          trees=[(r["job"]["tree"],r["status"],list(r.get("proposals",{}))) for r in rows],
                          pilot=chosen)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("prior","root"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    run(a.prior,a.root)
