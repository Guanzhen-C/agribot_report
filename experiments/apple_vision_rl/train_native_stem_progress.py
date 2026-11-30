"""Rehearse actual measured stem approach on the deployed native VLA sampler."""

from collections import Counter, defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import train_native_fifth_axis_reserve as base
from .build_native_stem_progress import RANGES, SCHEMA as EVIDENCE
from .continuous_chunk import EXECUTE_STEPS, HORIZON
from .continuous_joint_observation import TCP_AND_JOINTS
from .fit_continuous_launch_balance import PROMPT
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read


SCHEMA = "native-vla-measured-stem-direction-v1"


def progress_loss(observed_start, observed_end, predicted_start, predicted_end):
    wanted = observed_end-observed_start
    moved = predicted_end-predicted_start
    length = wanted.square().sum(-1).clamp_min(.002**2)
    fraction = (moved*wanted).sum(-1)/length
    cross = moved-fraction[:,None]*wanted
    missing_progress = F.relu(.70-fraction).square().mean()
    endpoint = F.smooth_l1_loss(moved/.020,wanted/.020,beta=.30)
    off_course = (cross/.020).square().mean()
    return .33*missing_progress+.52*endpoint+.15*off_course, fraction


def bank(a):
    manifest = a.data/"manifest.json"
    d = read(a.stem_progress)
    mandatory = fingerprints([manifest,a.urdf])
    pins = d["inputs"] | fingerprints([a.stem_progress,Path(__file__)])
    if (d["schema"] != EVIDENCE or d["arrays"] not in pins or
            any(d["inputs"].get(k) != v for k,v in mandatory.items())):
        raise ValueError("Require measured approach on this exact training split and arm")
    require_hashes(pins)
    rows = read(manifest)["rows"]
    train = {(r["tree"],r["site"]) for r in rows if r["split"] == "train"}
    held = {r["tree"] for r in rows if r["split"] != "train"}
    groups = {k:defaultdict(list) for k in RANGES}
    seen = set()
    for i,r in enumerate(d["rows"]):
        key = (r["proof"],r["time_ns"])
        if ((r["tree"],r["site"]) not in train or r["tree"] in held or key in seen or
                r["proof"] not in pins or not (r["panorama_support"] or r["wrist_support"])):
            raise ValueError("No held, duplicated, unsigned or optically unsupported windows")
        seen.add(key)
        groups[r["band"]][r["tree"]].append(i)
    with np.load(d["arrays"],allow_pickle=False) as f:
        x,s,y,finish = (f[k] for k in ("images","state","actions","measured_endpoint_m"))
    n = len(seen)
    if ((x.shape,s.shape,y.shape,finish.shape) != ((n,2,3,256,256),(n,14),(n,HORIZON,7),(n,3)) or
            x.dtype != np.uint8 or not all(np.isfinite(v).all() for v in (s,y,finish)) or
            len(groups["outer"]) < 3 or groups["outer"].keys() != groups["inner"].keys() or
            (np.linalg.norm(finish-s[:,:3],axis=1)<.002-1.e-7).any()):
        raise ValueError("Require matching physical prefixes in both distance bands on every training tree")
    return x,s,y,finish,groups,pins


def run(a):
    x,s,y,finish,groups,pins = bank(a)
    curriculum = base.bearing.curriculum
    stock = curriculum.whole.baseline.pinch.full
    previous,save = stock.wrist_flow,stock.save
    trees = sorted(groups["outer"])
    rng = np.random.default_rng(75431)
    generator = torch.Generator().manual_seed(75449)
    counts = {k:Counter() for k in RANGES}
    step = 0

    def learn(model,arm,images,state,words,actions):
        nonlocal step
        old,ctx = previous(model,arm,images,state,words,actions)
        step += 1
        if step%6 != 3:
            return old,ctx
        tree = trees[(step//6)%len(trees)]
        indices = [int(rng.choice(groups[k][tree])) for k in RANGES]
        generated = base.sampled_actions(model,x[indices],s[indices],[PROMPT]*len(indices),generator)
        native = generated.new_tensor(s[indices,8:],dtype=torch.float32)
        origin,_ = arm(native)
        trace,_ = arm(arm.joints(native,generated[:,:EXECUTE_STEPS]))
        start = trace.new_tensor(s[indices,:3])
        end = trace.new_tensor(finish[indices])
        geometry,fraction = progress_loss(start,end,origin,trace[:,-1])
        imitation,_ = curriculum.whole.handoff_loss(arm,s[indices],generated,y[indices])
        aperture = curriculum.keep_open_loss(generated)
        for k in RANGES:
            counts[k][tree] += 1
        print(json.dumps(dict(step=step,stem_progress_tree=tree,measured_direction_loss=float(geometry.detach()),
                              outer_inner_fraction=fraction.detach().cpu().tolist())),flush=True)
        return old+.72*geometry+.46*imitation+.14*aperture,ctx

    def signed(path,doc):
        if path.name == "protocol.json":
            if any(doc["inputs"][k] != pins[k] for k in doc["inputs"].keys() & pins.keys()):
                raise ValueError("Measured new supervision and the existing whole-task corpus disagree")
            doc |= dict(inputs=doc["inputs"]|pins,measured_stem_progress=SCHEMA,stem_progress_windows=len(x),
                        stem_progress_trees=trees,measured_endpoint_training_only=True)
        if path.name == "fit.json":
            require_hashes(pins)
            if any(set(c)!=set(trees) or min(c.values())<4 for c in counts.values()):
                raise ValueError("Each physical tree must receive sampled training in both stem approach bands")
            doc["results"][TCP_AND_JOINTS] |= dict(measured_stem_progress=SCHEMA,stem_progress_updates=counts)
        return save(path,doc)

    with patch.object(stock,"wrist_flow",learn),patch.object(stock,"save",signed):
        base.run(a)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","labels","fit","branch","shift-evidence","urdf","wrist","axis","joint4","local-pinch",
              "continuation","handoffs","direct","shifted-data","shifted-labels","pairs","camera-handoffs","fifth",
              "stem-progress","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--visited",type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--steps",type=int,default=360)
    p.add_argument("--lr",type=float,default=5.e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    if a.steps<180 or a.lr<=0.:
        p.error("Train the complete measured curriculum with valid positive optimization steps")
    torch.set_num_threads(2)
    run(a)
