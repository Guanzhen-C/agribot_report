"""Continual supervised/offline preference control for original branch collision labels."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import orchard_overview_panorama as optics
from .continuous_chunk import ACTION_DIM
from .continuous_dataset import sha256
from .continuous_joint_observation import TCP_AND_JOINTS,JointLayout
from .continuous_smolvla import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from .native_joint_actor import NativeJointSmolVLA
from .native_joint_chunk import SCHEMA
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read,save
from .train_coordinate_free_orchard import Portable
from .train_native_joint_panorama import weighted
from .train_orchard_panorama import panorama_inputs


def preferences(root,doc,eligible,table):
    definitions = read(root/"protocol.json")
    specs = {c["site"]:c for c in definitions["cases"]}
    pins = fingerprints([root/"protocol.json",Path(__file__)])
    results = defaultdict(list)
    for path in sorted(root.glob("*/evidence.json")):
        report = read(path)
        require_hashes(report["inputs"])
        site,tree = report["site"],report["tree"]
        pins |= report["inputs"]|fingerprints([path])
        lines = (path.parent/"branch_candidates.jsonl").read_text().splitlines()
        received = 0
        for row in map(json.loads,lines):
            i = row["row"]
            if (i not in specs[site]["rows"] or doc[i]["split"]!="train" or doc[i]["site"]!=site
                    or doc[i]["tree"]!=tree or not eligible[i] or row["positive"]["segments"]!=4
                    or not np.array_equal(np.asarray(row["positive"]["latent"],dtype=np.float32),table[i])):
                raise ValueError("The safe path must be paired with its original training observation")
            for candidate in row["branch_rejections"]:
                through = candidate["segments"]+1
                bad = np.asarray(candidate["latent"],dtype=np.float32)
                if (not 1<=through<=4 or bad.shape!=table[i].shape or np.any(np.abs(bad)>1.) or
                        not np.isfinite(bad).all() or not np.array_equal(bad[:,6],table[i,:,6])
                        or candidate["error"]!="A retimed setpoint intersects the native collision scene"
                        or not any("orchard_branches" in contact for contact in candidate["reported_objects"])):
                    raise ValueError("Require an independently rejected branch-contact trajectory")
                if np.linalg.norm((bad[:through,:6]-table[i,:through,:6]).sum(axis=0))>.2:
                    results[tree].append((i,through,bad))
                received += 1
        if received!=report["branch_pairs"]:
            raise ValueError("A motion preference is absent from the measured planning receipt")
    if len(results)<4 or sum(map(len,results.values()))<24:
        raise ValueError("Need at least 24 matched branch rejections spanning four genuine training trees")
    require_hashes(pins)
    return results,pins


def branch_loss(clean,teacher,negative,through):
    reference = teacher[:through,:6].sum(dim=0)
    wanted = negative[:through,:6].sum(dim=0)-reference
    length = wanted.norm().clamp_min(1.e-6)
    estimated = clean[:through,:6].sum(dim=0)-reference
    fraction = (estimated*wanted).sum()/(length*length)
    return F.relu(fraction-.20).square()


def flow(model,images,state,language,labels,negative,through,weight):
    data = model.batch(images,state,language)
    data[ACTION] = torch.from_numpy(labels).to(model.actor.device)
    p = model.policy
    y = p.prepare_action(data)
    core = p.model
    noise,t = core.sample_noise(y.shape,y.device), core.sample_time(len(images),y.device)
    fields = []
    hook = core.action_out_proj.register_forward_hook(lambda _m,_i,v:fields.append(v))
    try:
        with model.actor.autocast():
            rgb,masks = p.prepare_images(data)
            f = core(rgb,masks,data[OBS_LANGUAGE_TOKENS],data[OBS_LANGUAGE_ATTENTION_MASK],
                     p.prepare_state(data),y,noise=noise,time=t)
    finally:
        hook.remove()
    if len(fields)!=1 or fields[0].shape!=y.shape:
        raise RuntimeError("The native action projection changed")
    y = y[...,:ACTION_DIM]
    error = t[:,None,None]*(noise[...,:ACTION_DIM]-y-fields[0][...,:ACTION_DIM].float())
    joints,jaw = error[:,:4,:6].cumsum(dim=1),error[:,:4,6]
    base = (f[...,:ACTION_DIM].float().mean()+.55*F.huber_loss(joints,torch.zeros_like(joints),delta=.2)
            +.35*F.huber_loss(jaw,torch.zeros_like(jaw),delta=.2))
    ref = branch_loss((y+error)[-1],y[-1],torch.from_numpy(negative).to(y),through)
    return base+weight*ref, ref


def train(a):
    data = Portable(a.data,checked=True)
    labels = read(a.labels)
    require_hashes(labels["inputs"])
    if Path(labels["source_manifest"])!=a.data/"manifest.json" or data.doc["overview_panorama"]!=optics.document():
        raise ValueError("Use the original joint panorama corpus for branch matching")
    with np.load(labels["arrays"],allow_pickle=False) as npz:
        table,eligible = npz["labels"],npz["eligible"]
    pairs,pins = preferences(a.branch,data.rows,eligible,table)
    cfg = read(a.fit)["results"][TCP_AND_JOINTS]
    if cfg["native_latent"]!=SCHEMA or cfg["mounted_urdf_sha256"]!=sha256(a.urdf):
        raise ValueError("The previous native action head must match this exact arm")
    require_hashes({cfg["weights"]:cfg["weights_sha256"]})
    pins |= fingerprints([a.data/"manifest.json",a.fit,a.labels,a.urdf,Path(cfg["weights"])])
    rng = np.random.default_rng(47461)
    torch.manual_seed(47461)
    model = NativeJointSmolVLA(a.device,JointLayout.from_document(data.doc["layout"]),a.urdf)
    model.restore(Path(cfg["weights"]))
    opt = torch.optim.AdamW(model.actor.weights.values(),lr=a.lr)
    wide,narrow = [weighted(data.rows,eligible,b) for b in (True,False)]
    names = sorted(pairs)
    a.output.mkdir(parents=True,exist_ok=False)
    save(a.output/"protocol.json",dict(inputs=pins,steps=a.steps,lr=a.lr,preference_weight=a.weight,
        trees={t:len(pairs[t]) for t in names},seed=47461,
        scope="Same observed safe windows and model in both variants; only branch-prefix loss differs. No inference coordinates."))
    for step in range(1,a.steps+1):
        tree = names[int(rng.integers(len(names)))]
        source = pairs[tree]
        idx,through,bad = source[int(rng.integers(len(source)))]
        batch = np.r_[rng.choice(wide[0],2,p=wide[1]),rng.choice(narrow[0],1,p=narrow[1]),idx]
        x,s,task,_ = panorama_inputs(data,batch)
        model.policy.train()
        opt.zero_grad(set_to_none=True)
        loss,unsafe = flow(model,x,s,task,table[batch],bad,through,a.weight)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Nonfinite native action training")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.actor.weights.values(),5.,error_if_nonfinite=True)
        opt.step()
        if step%10==0 or step==1:
            print(json.dumps(dict(step=step,loss=float(loss.detach()),branch_penalty=float(unsafe.detach()))),flush=True)
    file = a.output/"native_joint_flow_to_tcp.safetensors"
    model.checkpoint(file)
    model.restore(file)
    require_hashes(pins)
    cfg |= dict(weights=str(file),weights_sha256=sha256(file),branch_training_steps=a.steps,
                branch_preference_weight=a.weight,preference_trees=len(names))
    save(a.output/"fit.json",dict(results={TCP_AND_JOINTS:cfg}))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","labels","branch","fit","urdf","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--lr",type=float,default=2.2e-5)
    p.add_argument("--steps",type=int,default=800)
    p.add_argument("--weight",type=float,required=True)
    args = p.parse_args()
    if args.weight<0. or args.weight>1. or args.steps<1:
        p.error("Expected measured supervision with a bounded preference coefficient")
    torch.set_num_threads(2)
    train(args)
