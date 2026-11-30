"""Compare cue-aligned depth reprojection to pooled input for wrist-view FQI."""

import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from parked_scene import WRIST_FOV
from . import joint_stem_value as joint
from . import wrist_view_q as wrist
from .active_views import FEATURE_DIM
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_stations import read, save
from .wrist_view_geometry import MIN_PARALLAX_M


SCHEMA = "cue-aligned-depth-reprojection-fqi-v1"
SLOT = 24
COMMON = 16
H = np.linspace(.029,.089,12)
LATERAL = np.array([-.008,0.,.008])
ALONG = np.linspace(.18,.96,25)
SURFACE_TOLERANCE_M = .007


def ray_states(points, depth, camera, fov):
    """A point behind a return is unobserved; it is not a free-space measurement."""
    height, width = depth.shape
    xyz = Rotation.from_quat(camera[3:]).inv().apply(points.reshape(-1,3)-camera[:3])
    f = width/(2.*math.tan(fov/2.))
    forward = xyz[:,0]
    scale = f/np.maximum(forward,.04)
    u = np.rint(width/2.-xyz[:,1]*scale).astype(int)
    v = np.rint(height/2.-xyz[:,2]*scale).astype(int)
    inside = (forward>=.04)&(0<=u)&(u<width)&(0<=v)&(v<height)
    measured = np.full(forward.shape,np.nan)
    measured[inside] = depth[v[inside],u[inside]]
    valid = np.isfinite(measured)&(.04<measured)&(measured<4.)
    delta = measured-forward
    free = valid&(delta>SURFACE_TOLERANCE_M)
    surface = valid&(abs(delta)<=SURFACE_TOLERANCE_M)
    return free.reshape(points.shape[:-1]),surface.reshape(points.shape[:-1])


def stem_slots(depth, camera, fov, cue, up, planned_eyes):
    descriptors = []
    center = np.asarray(cue)
    for eye in planned_eyes:
        right = np.cross(up,center-eye)
        factor = np.linalg.norm(right)
        if factor < 1e-7:
            raise ValueError("Arm viewing baseline is collinear with gravity")
        tip = (center+H[:,None,None]*up+LATERAL[None,:,None]*(right/factor)).reshape(-1,3)
        ray = eye+(tip[:,None,:]-eye)*ALONG[None,:,None]
        free, surface = ray_states(ray,depth,camera,fov)
        unknown = ~free & ~surface
        slots = []
        for subset in (slice(None),slice(0,12),slice(12,24),slice(24,36)):
            a,b,c = free[subset],surface[subset],unknown[subset]
            slots.extend((a.mean(),b.mean(),c.mean(),b.any(axis=1).mean(),
                          (c.mean(axis=1)>.5).mean(),a[:,-6:].mean()))
        descriptors.extend(slots)
    return np.asarray(descriptors,dtype=np.float32)


def replace_visual(pooled, depth, camera, fov, cue, up, eyes):
    x = np.concatenate((pooled[:COMMON],stem_slots(depth,camera,fov,cue,up,eyes))).astype(np.float32)
    if x.shape!=(FEATURE_DIM,) or not np.isfinite(x).all():
        raise ValueError("Projected context must match the pooled baseline input width")
    return x


def project_archive(data, folds):
    protocol, summary = (read(data/n) for n in ("protocol.json","summary.json"))
    starts = {c["tree"]:c for c in protocol["cases"]}
    frames = {(r["tree"],r["action"]):r for r in summary["records"]}
    output = {}
    for fold,cases in folds.items():
        transformed = []
        for e in cases:
            c = starts[e.tree]
            up = Rotation.from_quat(c["base"][3:]).inv().apply([0.,0.,1.])
            with np.load(c["front_path"],allow_pickle=False) as f:
                front = replace_visual(e.front_features,f["depth_m"],f["camera_in_base"],float(f["fov"]),
                                       e.cue,up,e.expected_cameras)
            images = {}
            for action,row in e.views.items():
                with np.load(frames[e.tree,action]["path"],allow_pickle=False) as f:
                    x = replace_visual(row["features"],f["depth_m"],f["camera_in_base"],WRIST_FOV,
                                       e.cue,up,e.expected_cameras)
                images[action] = row | dict(features=x)
            transformed.append(replace(e,front_features=front,views=images))
        output[fold] = transformed
    return output


def heuristic(e, h, legal):
    observation = e.front_features if not h else e.views[h[-1]]["features"]
    def value(a):
        f = observation[COMMON+a*SLOT:COMMON+(a+1)*SLOT]
        move = wrist.travel(e,h,a)
        return f[0]-.7*f[3]-.5*move+.2*bool(h and move>=MIN_PARALLAX_M)
    return max(legal,key=value)


def group_index(roster, protocol):
    keys = {r["tree"]:("strict" if r["audit_group"]=="strict" else
             "secondary" if r["audit_group"]=="secondary" else r["split"]) for r in roster["trials"]}
    counts = Counter(keys.values())
    seen = {r["tree"] for r in protocol["cases"]}
    rejected = {r["tree"] for r in protocol["skipped"]}
    if (seen&rejected or set(keys)!=seen|rejected or len(keys)!=len(roster["trials"]) or
            len(seen)+len(rejected)!=len(protocol["cases"])+len(protocol["skipped"])):
        raise ValueError("Every registered tree must appear exactly once, even when parked acquisition fails")
    return keys,counts


def groups(folds, keys):
    return {name:[e for batch in folds.values() for e in batch if keys[e.tree]==name]
            for name in sorted(set(keys.values()))}


def bootstrap_delta(scores, registered, challenger, baseline):
    differences = []
    for tree in registered:
        def values(algorithm):
            names = [f"{algorithm}_{seed}" for seed in wrist.SEEDS] if algorithm not in scores else [algorithm]
            return np.mean([any(row["tree"]==tree and row["strong_pair"] for row in scores[n]["rows"]) for n in names])
        differences.append(values(challenger)-values(baseline))
    delta = np.asarray(differences)
    rng = np.random.default_rng(20261121)
    simulated = rng.choice(delta,size=(4000,len(delta)),replace=True).mean(axis=1)
    return dict(delta_rate=float(delta.mean()), ci95=np.quantile(simulated,[.025,.975]).tolist(),
                trees=len(delta), paired_by="tree; average the three seeds within a tree before resampling")


def run(data, label_file, roster_path, output):
    folds, labels, sources = joint.labelled_views(data,label_file)
    protocol = read(data/"protocol.json")
    expected = protocol["inputs"].get(str(roster_path))
    if expected is None or expected!=file_hash(roster_path):
        raise ValueError("An edited or unrelated prospective roster cannot score this capture")
    roster = read(roster_path)
    keys, registered = group_index(roster,protocol)
    planned = project_archive(data,folds)
    pools, projected = groups(folds,keys),groups(planned,keys)
    output.mkdir(parents=True,exist_ok=False)
    scores = {name:{} for name in registered}
    settings = []
    for name,batch in pools.items():
        scores[name]["fixed_order"] = joint.evaluate(lambda e,h,legal:legal[0],batch,labels)
        scores[name]["projected_heuristic"] = joint.evaluate(heuristic,projected[name],labels)
    for features, fit_folds, score_groups, visual in (
            ("geometry",folds,pools,False),("rgbd",folds,pools,True),("projected",planned,projected,True)):
        original = wrist.transitions(fit_folds["train"])
        for objective in (("joint",) if not visual else ("identity","joint")):
            levels = joint.revalue(original,labels) if objective=="joint" else original
            for seed in wrist.SEEDS:
                models, loss = wrist.train(levels,visual,seed)
                name = f"{objective}_{features}_{seed}"
                model_path = output/f"{name}.npz"
                tensors = {f"horizon_{h}_{k}":v.detach().numpy() for h,net in models.items() for k,v in net.state_dict().items()}
                np.savez_compressed(model_path,**tensors,schema=SCHEMA,features=features,use_vision=visual,actions=wrist.HYPOTHESES)
                settings.append(dict(name=name,features=features,objective=objective,seed=seed,loss=loss,
                                     checkpoint=str(model_path),sha256=file_hash(model_path)))
                for group,batch in score_groups.items():
                    scores[group][name] = joint.evaluate(lambda e,h,legal:wrist.act(models,e,h,legal,visual),batch,labels)
                print(json.dumps(dict(model=name,trained=True)),flush=True)
    comparative = {group:{other:bootstrap_delta(scores[group],sorted(t for t in keys if keys[t]==group),"joint_projected",other)
                          for other in ("joint_geometry","joint_rgbd","identity_projected","projected_heuristic","fixed_order")}
                   for group in ("strict","secondary")}
    sources.update(fingerprints([Path(__file__),roster_path]))
    require_hashes(sources)
    save(output/"comparison.json",dict(schema=SCHEMA,sources=sources,registered=registered,admitted={k:len(v) for k,v in pools.items()},
          settings=settings,results=scores,paired_strong_rate_delta=comparative,
          scope="Same native frames, reward labels, Q widths, seeds and camera budgets. Stem masks are labels only. No moving-arm execution."))
    summary = {g:{n:[r["outcomes"].get("correct",0),r["strong_pairs"],r["joint_oracle_available"]] for n,r in v.items()}
               for g,v in scores.items() if g in ("strict","secondary")}
    print(json.dumps(summary),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","labels","roster","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    run(a.data,a.labels,a.roster,a.output)


if __name__=="__main__":
    main()
