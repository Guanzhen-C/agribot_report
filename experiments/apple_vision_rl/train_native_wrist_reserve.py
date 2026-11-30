"""Retain the whole-task VLA and teach the same flow head to unwind its measured wrist."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import train_shifted_native_custody as stock
from .build_wrist_reserve_demonstrations import SCHEMA as WRIST_SCHEMA
from .continuous_chunk import EXECUTE_STEPS,HORIZON
from .continuous_dataset import sha256
from .continuous_joint_observation import JointLayout,TCP_AND_JOINTS
from .continuous_smolvla import ACTION,OBS_LANGUAGE_ATTENTION_MASK,OBS_LANGUAGE_TOKENS
from .fit_continuous_launch_balance import PROMPT
from .grounded_native_joint_actor import GroundedNativeJointVLA,SCHEMA
from .native_fk_loss import TrajectoryFK,trajectory_loss
from .orchard_overview_panorama import SCOPE
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save
from .train_coordinate_free_orchard import Portable
from .train_grounded_trajectory import compare
from .train_native_branch_preference import preferences
from .train_native_joint_panorama import weighted
from .train_orchard_panorama import panorama_inputs


SEED = 53284
NEAR_RAD = .45


def inward_sign(angles,lower,upper):
    return (angles-lower<upper-angles)*2-1


def cross_tree_windows(data,labels,eligible,lo,hi):
    q = data.state[:,13]
    gap = np.minimum(q-lo,hi-q)
    directed = (labels[:,:EXECUTE_STEPS,5]*inward_sign(q,lo,hi)[:,None]).cumsum(1)
    use = eligible&(gap>.001)&(gap<NEAR_RAD)&(directed.min(axis=1)>-.015)&(directed[:,-1]>.075)
    found = defaultdict(list)
    for i in np.flatnonzero(use):
        row = data.rows[i]
        if row["split"]=="train" and row["scope"] in ("physical_complete",SCOPE):
            found[row["tree"]].append(i)
    if len(found)<3 or sum(map(len,found.values()))<35:
        raise ValueError("Require real inward wrist supervision across multiple training trees")
    return found


def directed_wrist_loss(start,clean,teacher,lo,hi):
    direction = torch.where(start-lo<hi-start,1.,-1.)[:,None]
    want = (teacher[:,:EXECUTE_STEPS,5]*direction).cumsum(1)
    got = (clean[:,:EXECUTE_STEPS,5]*direction).cumsum(1)
    active = want>.02
    missing = F.relu((.75*want-got)/.2)
    return (F.smooth_l1_loss(missing,torch.zeros_like(missing),reduction="none",beta=.5)*active).sum()/active.sum().clamp_min(1)


def wrist_flow(model,arm,images,state,text,actions):
    data = model.batch(images,state,text)
    data[ACTION] = torch.from_numpy(actions).to(model.actor.device)
    policy,core = model.policy,model.policy.model
    teacher = policy.prepare_action(data)
    noise = core.sample_noise(teacher.shape,teacher.device)
    # Near-noise inputs keep the correction conditional on measured RGB and proprioception.
    t = torch.rand(len(images),device=teacher.device)*.23+.75
    predicted = []
    token = core.action_out_proj.register_forward_hook(lambda _m,_i,value:predicted.append(value))
    try:
        with model.condition(images),model.actor.autocast():
            rgb,mask = policy.prepare_images(data)
            flow = core(rgb,mask,data[OBS_LANGUAGE_TOKENS],data[OBS_LANGUAGE_ATTENTION_MASK],
                        policy.prepare_state(data),teacher,noise=noise,time=t)
    finally:
        token.remove()
    if len(predicted)!=1 or predicted[0].shape!=teacher.shape:
        raise RuntimeError("The native VLA action field contract changed")
    target = teacher[...,:7]
    clean = target+t[:,None,None]*(noise[...,:7]-target-predicted[0][...,:7].float())
    q = torch.as_tensor(state[:,13],device=teacher.device,dtype=torch.float32)
    inward = directed_wrist_loss(q,clean,teacher[...,:7],arm.low[5],arm.high[5])
    continuity,_ = trajectory_loss(arm,state[:,8:],clean,teacher[...,:7])
    shape = F.smooth_l1_loss(clean[:,:EXECUTE_STEPS],teacher[:,:EXECUTE_STEPS,:7],beta=.2)
    return .30*flow[...,:7].float().mean()+.22*shape+.08*continuity+.55*inward,inward


def train(a):
    data = Portable(a.data,checked=True)
    manifest = a.data/"manifest.json"
    wrist,label,witness,previous = map(read,(a.wrist,a.labels,a.shift_evidence,a.fit))
    start = previous["results"][TCP_AND_JOINTS]
    if (wrist["schema"]!=WRIST_SCHEMA or wrist["inputs"].get(str(manifest))!=sha256(manifest) or
            Path(label["source_manifest"])!=manifest or not label.get("jaw_closure_projection") or
            start.get("image_only_context")!=SCHEMA or start["mounted_urdf_sha256"]!=sha256(a.urdf)):
        raise ValueError("Use exact measured wrist data and the verified full-task native action checkpoint")
    pins = label["inputs"]|wrist["inputs"]|witness["inputs"]|{start["weights"]:start["weights_sha256"]}
    pins |= fingerprints([a.wrist,a.labels,a.shift_evidence,a.fit,a.urdf,manifest,Path(__file__),Path(stock.__file__)])
    require_hashes(pins)
    with np.load(wrist["arrays"],allow_pickle=False) as file:
        rx,rs,ry = (file[k] for k in ("images","state","actions"))
    n = len(wrist["rows"])
    if (rx.shape,rs.shape,ry.shape)!=((n,2,3,256,256),(n,14),(n,HORIZON,7)) or rx.dtype!=np.uint8:
        raise ValueError("The original camera, encoder and action measurements must align")
    held = {r["tree"] for r in data.rows if r["split"]!="train"}
    episodes = defaultdict(list)
    for i,row in enumerate(wrist["rows"]):
        if row["tree"] in held:
            raise ValueError("No held tree can be used for wrist supervision")
        episodes[row["episode"]].append(i)
    with np.load(label["arrays"],allow_pickle=False) as file:
        labels,eligible = file["labels"],file["eligible"]
    layout = JointLayout.from_document(data.doc["layout"])
    ordinary = cross_tree_windows(data,labels,eligible,layout.lower[5],layout.upper[5])
    shifted,custody = stock.pools(data,eligible,labels,witness)
    corrective = stock.recovery_pool(data,eligible,witness)
    branches,signed = preferences(a.branch,data.rows,eligible,labels)
    pins |= signed
    old,weights = weighted(data.rows,eligible,False)
    validation = np.flatnonzero(eligible & np.array([r["split"]=="validation" for r in data.rows]))
    validation = validation[np.linspace(0,len(validation)-1,min(len(validation),128),dtype=int)]
    model = GroundedNativeJointVLA(a.device,layout,a.urdf)
    model.restore(Path(start["weights"]))
    arm = TrajectoryFK(a.urdf).to(a.device)
    params = model.trainable()
    opt = torch.optim.AdamW(params,lr=a.lr)
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    initial = compare(model,data,validation)
    a.output.mkdir(parents=True,exist_ok=False)
    save(a.output/"protocol.json",dict(inputs=pins,steps=a.steps,seed=SEED,
         physical_escape_counts={k:len(v) for k,v in episodes.items()},
         ordinary_inward_counts={k:len(v) for k,v in ordinary.items()},
         scope="Wrist direction is supervised only in training. Runtime gets real pixels, measured robot state and language."))
    for step in range(1,a.steps+1):
        row,through,wrong = stock.choose(rng,branches)
        stage = stock.SCHEDULE[(step-1)%len(stock.SCHEDULE)]
        early = shifted if step%2 else corrective
        ids = np.r_[rng.choice(old,p=weights),stock.choose(rng,early),stock.choose(rng,custody[stage]),row]
        x,s,text,_ = panorama_inputs(data,ids)
        model.policy.train()
        opt.zero_grad(set_to_none=True)
        loss,_ = stock.conditioned_loss(model,arm,x,s,text,labels[ids],wrong,through,.45)
        if not bool(torch.isfinite(loss)):
            raise ValueError("Invalid whole-task native action update")
        loss.backward()
        i,j = stock.choose(rng,episodes),stock.choose(rng,ordinary)
        x,s,text,_ = panorama_inputs(data,np.array([j]))
        escape,inward = wrist_flow(model,arm,np.concatenate([rx[i:i+1],x]),np.concatenate([rs[i:i+1],s]),
                                   [PROMPT,*text],np.concatenate([ry[i:i+1],labels[j:j+1]]))
        if not bool(torch.isfinite(escape)):
            raise ValueError("Invalid inward wrist update")
        (.50*escape).backward()
        torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
        opt.step()
        print(json.dumps(dict(step=step,train_loss=float((loss.detach()+.50*escape.detach())),
                              wrist_direction_loss=float(inward.detach()))),flush=True)
    path = a.output/"grounded_native_joint_flow.safetensors"
    model.checkpoint(path)
    model.restore(path)
    final = compare(model,data,validation)
    require_hashes(pins)
    save(a.output/"fit.json",dict(results={TCP_AND_JOINTS:start|dict(weights=str(path),weights_sha256=sha256(path),
         wrist_specialized_updates=a.steps,original_contract_unchanged=True)}))
    save(a.output/"comparison.json",dict(before=initial,after=final,scope="Open-loop guard against full-task regression, not a harvest."))
    print(json.dumps(dict(before=initial,after=final)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","labels","fit","branch","shift-evidence","urdf","wrist","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--steps",type=int,default=360)
    p.add_argument("--lr",type=float,default=9.e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    if a.steps<=0 or a.lr<=0.:
        p.error("Use a bounded positive optimization schedule")
    torch.set_num_threads(2)
    train(a)
