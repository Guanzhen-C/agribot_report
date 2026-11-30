"""Teach the native action flow to steer the wrist from far outside the camera view."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import train_native_active_wrist_view as active
from .continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_GAP_M
from .continuous_joint_observation import TCP_AND_JOINTS
from .export_far_wrist_recovery import SCHEMA as EVIDENCE, VISITED
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read


SCHEMA = "native-vla-physical-far-wrist-recovery-v1"


def recovery_progress(initial, measured, proposal):
    wanted, actual = measured-initial, proposal-initial
    magnitude = wanted.square().sum(dim=-1).clamp_min(.015**2)
    fraction = (actual*wanted).sum(dim=-1)/magnitude
    directed = F.relu(.72-fraction).square().mean()
    endpoint = F.smooth_l1_loss(actual/.10,wanted/.10,beta=.40)
    forward = F.relu(.80*wanted[:,0]-actual[:,0])
    front = F.smooth_l1_loss(forward/.10,torch.zeros_like(forward),beta=.30)
    return .48*directed+.38*endpoint+.14*front, fraction


def bank(a):
    d = read(a.far_wrist)
    manifest = a.data/"manifest.json"
    required = fingerprints([manifest,a.urdf])
    pins = d["inputs"]|fingerprints([a.far_wrist,Path(__file__)])
    if (d["schema"]!=EVIDENCE or d["arrays"] not in pins or
            any(d["inputs"].get(k)!=v for k,v in required.items())):
        raise ValueError("Require signed real far-view trajectories from the original plant and tree split")
    require_hashes(pins)
    roster = read(manifest)["rows"]
    train = {(r["site"],r["tree"]) for r in roster if r["split"]=="train"}
    held = {r["tree"] for r in roster if r["split"]!="train"}
    groups = defaultdict(lambda: ([],[]))
    rows,seen,proofs = d["rows"],set(),{}
    for i,r in enumerate(rows):
        name,t = r["recording"],r["stamp_ns"]
        path = r["proof"]
        if ((r["site"],r["tree"]) not in train or r["tree"] in held or path not in pins or (name,t) in seen or
                not .18<=r["distance_m"]<=.65 or not 60.<=r["start_angle"]<=180. or
                r["start_angle"]-r["after_angle"]<.8 or not t<r["after_ns"]<=r["next_wrist_support_ns"]):
            raise ValueError("No held, repeated, off-contract or unwitnessed motion may supervise wrist recovery")
        if path not in proofs:
            proofs[path] = read(Path(path))
        proof = proofs[path]
        if (proof["schema"]!=VISITED or proof["site"]!=r["site"] or proof["tree"]!=r["tree"] or
                proof["episode"]!=name or len(proof["tray_witnesses"])!=5):
            raise ValueError("Every commanded prefix needs the same fruit's fully verified original demonstration")
        groups[r["tree"]][int(r["start_angle"]>=90.)].append(i)
        seen.add((name,t))
    with np.load(d["arrays"],allow_pickle=False) as z:
        x,s,y,p,b,e = (z[k] for k in ("images","state","actions","reference_points","start_ray","measured_after_ray"))
    shape = len(rows)
    if ((x.shape,s.shape,y.shape,p.shape,b.shape,e.shape)!=((shape,2,3,256,256),(shape,14),(shape,HORIZON,7),
                      (shape,3),(shape,3),(shape,3)) or x.dtype!=np.uint8 or
            any(not np.isfinite(v).all() for v in (s,y,p,b,e)) or (s[:,7]<.82*MAX_GAP_M).any() or
            ((y[:,:EXECUTE_STEPS,6]+1.)*.5<.81999).any() or
            any(not np.allclose(np.linalg.norm(v,axis=1),1.,rtol=0.,atol=2.e-6) for v in (b,e)) or
            not np.allclose(np.degrees(np.arccos(np.clip(b[:,0],-1.,1.))),[r["start_angle"] for r in rows],atol=1.e-5) or
            not np.allclose(np.degrees(np.arccos(np.clip(e[:,0],-1.,1.))),[r["after_angle"] for r in rows],atol=1.e-5)):
        raise ValueError("The native observations, witnessed bearings and exact open-jaw motor controls must agree")
    if len(groups)<5 or sum(bool(v[1]) for v in groups.values())<4 or min(sum(map(len,v)) for v in groups.values())<3:
        raise ValueError("Need physically observed large turns with different trees and initial fields of view")
    return x,s,y,p,b,e,groups,pins


def run(a):
    x,s,y,p,b,e,groups,pins = bank(a)
    stock = active.advance.recovery.sampled.pinch.full
    previous,save = stock.wrist_flow,stock.save
    rng = np.random.default_rng(79941)
    keys = sorted(groups)
    updates = Counter()
    wide = Counter()
    step = 0

    def learn(model,arm,frames,state,strings,commands):
        nonlocal step
        loss,metrics = previous(model,arm,frames,state,strings,commands)
        step += 1
        if step%12!=6:
            return loss,metrics
        tree = keys[(step//12)%len(keys)]
        moderate,far = groups[tree]
        if moderate and far:
            ids = [int(rng.choice(moderate)),int(rng.choice(far))]
        else:
            ids = [int(i) for i in rng.choice(moderate or far,size=2,replace=False)]
        generated = active.advance.recovery.sampled.same_noise_pair(model,x[ids],s[ids],int(rng.integers(2**31)))
        state = generated.new_tensor(s[ids,8:],dtype=torch.float32)
        tip,rotation = arm(arm.joints(state,generated[:,:EXECUTE_STEPS]))
        ray = active.optics.bearing(tip[:,-1],rotation[:,-1],state.new_tensor(p[ids]))
        turn,fraction = recovery_progress(ray.new_tensor(b[ids]),ray.new_tensor(e[ids]),ray)
        imitation,_ = active.optics.curriculum.whole.handoff_loss(arm,s[ids],generated,y[ids])
        jaw = active.optics.curriculum.keep_open_loss(generated)
        updates[tree] += 1
        wide[tree] += sum(i in far for i in ids)
        print(json.dumps(dict(step=step,far_wrist_recovery_tree=tree,turn_loss=float(turn.detach()),
            measured_direction_fraction=fraction.detach().cpu().tolist(),kept_open_loss=float(jaw.detach()))),flush=True)
        return loss+.62*turn+.34*imitation+.26*jaw,metrics

    def signed(path,doc):
        if path.name=="protocol.json":
            if any(pins[k]!=doc["inputs"][k] for k in pins.keys()&doc["inputs"].keys()):
                raise ValueError("The far and whole-task datasets must agree on every shared observation source")
            doc |= dict(inputs=doc["inputs"]|pins,far_wrist_recovery=SCHEMA,far_wrist_trees=keys,
                        rays_and_physical_target_training_only=True)
        if path.name=="fit.json":
            require_hashes(pins)
            if (set(updates)!=set(keys) or min(updates.values())<5 or
                    any(wide[t]<5 for t in keys if groups[t][1])):
                raise ValueError("Checkpoints must rehearse all distinct trees and available extreme directions")
            doc["results"][TCP_AND_JOINTS] |= dict(far_wrist_recovery=SCHEMA,
                far_wrist_updates=updates,extreme_wrist_examples=wide)
        return save(path,doc)

    with patch.object(stock,"wrist_flow",learn),patch.object(stock,"save",signed):
        active.run(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","labels","fit","branch","shift-evidence","urdf","wrist","axis","joint4","local-pinch",
              "continuation","handoffs","direct","shifted-data","shifted-labels","pairs","camera-handoffs","fifth",
              "stem-progress","large-pinch","post-turn","far-wrist","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--visited",type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--steps",type=int,default=720)
    p.add_argument("--lr",type=float,default=3.5e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    if a.steps<720 or a.lr<=0.:
        p.error("Require the full view, grasp and custody schedule")
    torch.set_num_threads(2)
    run(a)
