"""Rehearse physically demonstrated large wrist corrections on sampled VLA actions."""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from . import train_native_local_pinch_contrasts as local
from . import train_native_stem_progress as full
from . import train_sampled_native_pinch as sampled
from .continuous_chunk import EXECUTE_STEPS, MAX_GAP_M
from .continuous_joint_observation import TCP_AND_JOINTS
from .native_joint_chunk import NativeChunk
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read


SCHEMA = "native-vla-verified-large-open-pinch-recovery-v1"
SOURCE = "verified-original-near-orthogonal-open-pinch-recovery-v1"


def signed_axis_progress(start, desired, actual):
    wanted, got = desired - start[:,None], actual - start[:,None]
    norm = wanted.square().sum(dim=-1)
    active = norm >= .020**2
    signed = (wanted * got).sum(dim=-1) / norm.clamp_min(.020**2)
    deficit = (F.relu(.72-signed).square()*active).sum()/active.sum().clamp_min(1)
    track = F.smooth_l1_loss(got/.15,wanted/.15,beta=.35)
    return .60*deficit + .40*track, (signed*active).sum()/active.sum().clamp_min(1)


def wrist_branch(arm,state,generated,teacher):
    q = generated.new_tensor(state[:,8:],dtype=torch.float32)
    _,base = arm(q)
    _,recorded = arm(arm.joints(q,generated.new_tensor(teacher,dtype=torch.float32)[:,:EXECUTE_STEPS]))
    _,proposed = arm(arm.joints(q,generated[:,:EXECUTE_STEPS]))
    return signed_axis_progress(base[...,1],recorded[...,1],proposed[...,1])


def bank(a):
    draft = argparse.Namespace(**(vars(a)|dict(local_pinch=a.large_pinch)))
    x,s,y,reference,groups,trees,pins = local.register(draft,minimum_trees=2)
    rows = read(a.large_pinch)["rows"]
    phases = sampled.pinch.GROUPS
    native = NativeChunk(a.urdf)
    broad = {}
    witnesses = {}
    for i,row in enumerate(rows):
        path = Path(row["proof"])
        if path not in witnesses:
            proof = read(path)
            evidence = proof["large_open_pinch"]
            if (str(path) not in pins or evidence["schema"] != SOURCE or evidence["initial_axis_deg"]<60. or
                    evidence["recovered_axis_deg"]>25. or len(proof["tray_witnesses"])!=5 or
                    evidence["initial_axis_deg"]-evidence["recovered_axis_deg"]<35.):
                raise ValueError("Only physically corrected large-angle and same-fruit retained demonstrations")
            witnesses[path] = proof
        correction = witnesses[path]["large_open_pinch"]
        if row["tree"]!=witnesses[path]["tree"] or row["site"]!=witnesses[path]["site"]:
            raise ValueError("The synchronized window must refer to its original tree and physical result")
        if row["kind"] != phases[0] or not correction["ready_ns"] <= row["time_ns"] < correction["recovered_ns"]:
            continue
        start = Rotation.from_quat(s[i,3:7]).as_matrix()[:,1]
        angle = np.rad2deg(np.arccos(np.clip(abs(start @ reference[i,:,1]),0.,1.)))
        if angle<48. or s[i,7]<.82*MAX_GAP_M:
            continue
        targets,joints,_ = native.decode(s[i],y[i])
        axis = native.arm.pose(joints[EXECUTE_STEPS-1])[1].as_matrix()[:,1]
        after = np.rad2deg(np.arccos(np.clip(abs(axis @ reference[i,:,1]),0.,1.)))
        if angle-after>=2. and targets[:EXECUTE_STEPS,6].min()>=.82*MAX_GAP_M:
            broad.setdefault(row["tree"],[]).append(i)
    common = sorted(t for t in trees if len(broad.get(t,[]))>=2)
    if len(common)<2:
        raise ValueError("Need measured large-angle recovering prefixes and aligned closure on at least two original trees")
    return x,s,y,reference,broad,groups[phases[1]],common,pins|fingerprints([Path(__file__)])


def run(a):
    image,state,teacher,reference,broad,close,trees,pins = bank(a)
    stock = sampled.pinch.full
    previous,save = stock.wrist_flow,stock.save
    rng = np.random.default_rng(78102)
    counts = Counter()
    step = 0

    def learn(model,arm,frames,measured,words,labels):
        nonlocal step
        loss,score = previous(model,arm,frames,measured,words,labels)
        step += 1
        if step%9 != 1:
            return loss,score
        tree = trees[(step//9)%len(trees)]
        ids = [int(rng.choice(pool[tree])) for pool in (broad,close)]
        forecast = sampled.same_noise_pair(model,image[ids],state[ids],int(rng.integers(2**31)))
        branch,fraction = wrist_branch(arm,state[ids[:1]],forecast[:1],teacher[ids[:1]])
        physical,(progress,axis,jaw) = sampled.physical_loss(arm,state[ids],forecast,teacher[ids],reference[ids])
        counts[tree] += 1
        print(json.dumps(dict(step=step,orthogonal_pinch_tree=tree,signed_branch=float(fraction.detach()),
                              branch_loss=float(branch.detach()),axis_loss=float(axis.detach()),
                              jaw_loss=float(jaw.detach()),position_progress_loss=float(progress.detach()))),flush=True)
        return loss+.50*branch+.63*physical,score

    def signed(path,doc):
        if path.name=="protocol.json":
            if any(doc["inputs"][k]!=pins[k] for k in doc["inputs"].keys()&pins.keys()):
                raise ValueError("Conflicting signatures with the existing full-task action corpus")
            doc |= dict(large_open_pinch=SCHEMA,orthogonal_training_trees=trees,inputs=doc["inputs"]|pins,
                        rotation_and_custody_witnesses_are_training_only=True)
        if path.name=="fit.json":
            require_hashes(pins)
            if set(counts)!=set(trees) or min(counts.values())<4:
                raise ValueError("No checkpoint without actual sampled updates on all qualified trees")
            doc["results"][TCP_AND_JOINTS] |= dict(large_open_pinch=SCHEMA,orthogonal_pinch_updates=counts)
        return save(path,doc)

    with patch.object(stock,"wrist_flow",learn),patch.object(stock,"save",signed):
        full.run(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","labels","fit","branch","shift-evidence","urdf","wrist","axis","joint4","local-pinch",
              "continuation","handoffs","direct","shifted-data","shifted-labels","pairs","camera-handoffs","fifth",
              "stem-progress","large-pinch","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--visited",type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--steps",type=int,default=360)
    p.add_argument("--lr",type=float,default=4.e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    if a.steps<180 or a.lr<=0.:
        p.error("Require a positive optimization schedule alongside the full native policy")
    torch.set_num_threads(2)
    run(a)
