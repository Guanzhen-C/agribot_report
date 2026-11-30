"""Rehearse real current-policy recovery starts with the deployed native sampler."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import train_native_visited_harvest as physical
from . import train_sampled_native_pinch as baseline
from .continuous_chunk import EXECUTE_STEPS, HORIZON
from .continuous_joint_observation import TCP_AND_JOINTS
from .fit_continuous_launch_balance import PROMPT
from .native_fk_loss import trajectory_loss
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read
from .train_grounded_trajectory import jaw_transition_loss


SCHEMA = "verified-visited-policy-free-sampled-handoff-v1"
FRONTIER_NS = 2_400_000_000
LATER = physical.STAGES[1:]


def frontier(rows, labels):
    by_episode = defaultdict(list)
    for i, r in enumerate(rows):
        if (r["stage"] == "approach_recovery" and
                np.max(np.abs(np.cumsum(labels[i, :EXECUTE_STEPS, :6], axis=0))) >= .06):
            by_episode[r["proof"]].append(i)
    windows = defaultdict(list)
    for indices in by_episode.values():
        indices.sort(key=lambda i: rows[i]["time_ns"])
        first = rows[indices[0]]["time_ns"]
        for i in indices:
            if 0 <= rows[i]["time_ns"]-first <= FRONTIER_NS:
                windows[rows[i]["tree"]].append(i)
    if len(windows) < 2 or sum(map(len,windows.values())) < 8:
        raise ValueError("Require physically moving starts on at least two current-policy trees")
    return windows


def bank(a):
    admitted = read(a.handoffs)
    document = Path(admitted["dataset"])
    if admitted["approved"] is not True or len(admitted["trees"]) < 2 or str(document) not in admitted["inputs"]:
        raise ValueError("No partial or single-tree collection can update the current policy")
    teacher = read(document)
    if teacher["schema"] != physical.SCHEMA:
        raise ValueError("Use the native, fully observed original custody corpus")
    manifest = a.data/"manifest.json"
    base_stamp = fingerprints([manifest, a.urdf, a.fit, a.handoffs, Path(__file__)])
    origins = admitted["inputs"], teacher["inputs"]
    if any(origins[0][k] != origins[1][k] for k in origins[0].keys() & origins[1].keys()):
        raise ValueError("Collection and data export have inconsistent input signatures")
    inputs = origins[0] | origins[1] | base_stamp
    start = read(a.fit)["results"][TCP_AND_JOINTS]
    if (admitted["inputs"].get(start["weights"]) != start["weights_sha256"] or
            any(teacher["inputs"].get(str(p)) != base_stamp[str(p)] for p in (manifest,a.urdf)) or
            any(str(p) not in teacher["inputs"] for p in (manifest,a.urdf,Path(teacher["arrays"])))):
        raise ValueError("These handoffs must originate in this exact VLA, mount and orchard split")
    require_hashes(inputs)
    rows = teacher["rows"]
    enrolled = read(manifest)["rows"]
    held = {r["tree"] for r in enrolled if r["split"] != "train"}
    train = {(r["tree"],r["site"]) for r in enrolled if r["split"] == "train"}
    with np.load(teacher["arrays"],allow_pickle=False) as arrays:
        x,state,act = [arrays[k] for k in ("images","state","actions")]
    n = len(rows)
    if (x.shape,state.shape,act.shape) != ((n,2,3,256,256),(n,14),(n,HORIZON,7)) or x.dtype != np.uint8:
        raise ValueError("Original image, measured joint state and seven-axis command must stay unchanged")
    others = defaultdict(lambda: defaultdict(list))
    for i,r in enumerate(rows):
        if r["tree"] in held or (r["tree"],r["site"]) not in train or r["stage"] not in physical.STAGES:
            raise ValueError("No held or synthetic recording may enter this fine-tune")
        if r["stage"] in LATER:
            others[r["stage"]][r["tree"]].append(i)
    if set(others) != set(LATER):
        raise ValueError("Require real grip, detachment, custody, release and stow data from the new cohort")
    return x, state, act, frontier(rows,act), others, inputs


def handoff_loss(arm, state, generated, recorded):
    teacher = torch.as_tensor(recorded, dtype=torch.float32, device=generated.device)
    angles = torch.as_tensor(state[:,8:], dtype=torch.float32, device=generated.device)
    true_q = arm.joints(angles, teacher[:,:EXECUTE_STEPS])
    sampled_q = arm.joints(angles, generated[:,:EXECUTE_STEPS])
    _, initial = arm(angles)
    _, wanted = arm(true_q[:,-1])
    _, seen = arm(sampled_q[:,-1])
    tracking, progress = trajectory_loss(arm, state[:,8:], generated, teacher)
    rotation = physical.orientation_progress(initial,wanted,seen)
    grasp = jaw_transition_loss(state[:,7],generated,teacher)
    mimic = F.smooth_l1_loss(generated[:,:EXECUTE_STEPS],teacher[:,:EXECUTE_STEPS],beta=.15)
    continuation = F.smooth_l1_loss(generated[:,EXECUTE_STEPS:],teacher[:,EXECUTE_STEPS:],beta=.22)
    return (.42*tracking+.34*rotation+.40*grasp+.30*mimic+.08*continuation,
            dict(progress=progress, orientation=rotation, aperture=grasp))


def run(a):
    x,s,y,opening,remaining,pins = bank(a)
    stock = baseline.pinch.full
    old,write = stock.wrist_flow,stock.save
    rng = np.random.default_rng(66702)
    sample_rng = torch.Generator().manual_seed(66709)
    counts = Counter()
    calls = 0

    def learn(model, arm, images, state, text, commands):
        nonlocal calls
        base, current = old(model,arm,images,state,text,commands)
        calls += 1
        if calls%6 not in (2,5):
            return base,current
        stage = "approach_recovery" if calls%6==2 else LATER[(calls//6)%len(LATER)]
        pool = opening if stage=="approach_recovery" else remaining[stage]
        trees = rng.choice(sorted(pool),min(2,len(pool)),replace=False)
        i = [rng.choice(pool[t]) for t in trees]
        proposed = baseline.reserve.sampled_actions(model,x[i],s[i],[PROMPT]*len(i),sample_rng)
        value,metrics = handoff_loss(arm,s[i],proposed,y[i])
        counts[stage] += 1
        if counts[stage]==1 or counts[stage]%10==0:
            print(json.dumps(dict(handoff_step=calls, rehearsal=stage, loss=float(value.detach()),
                    **{k:float(v.detach()) for k,v in metrics.items()})),flush=True)
        return base+.70*value,current

    def certified(path, result):
        if path.name=="protocol.json":
            result |= dict(inputs=result["inputs"]|pins,sampled_real_handoffs=SCHEMA,
                 first_moving_windows={k:len(v) for k,v in opening.items()}, phase_supervision_not_actor_input=True)
        if path.name=="fit.json":
            require_hashes(pins)
            if set(counts)!=set(physical.STAGES):
                raise ValueError("The full measured task must have actually been rehearsed")
            result["results"][TCP_AND_JOINTS] |= dict(sampled_real_handoffs=SCHEMA,handoff_update_counts=dict(counts))
        return write(path,result)

    with patch.object(stock,"wrist_flow",learn), patch.object(stock,"save",certified):
        baseline.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","labels","fit","branch","shift-evidence","urdf","wrist","axis",
                "joint4","local-pinch","continuation","handoffs","output"):
        p.add_argument("--"+key, type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--visited",type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--steps",type=int,default=360)
    p.add_argument("--lr",type=float,default=6.e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    if a.steps < 30 or a.lr <= 0.:
        p.error("The positive optimization schedule must cover every measured custody stage")
    torch.set_num_threads(2)
    run(a)
