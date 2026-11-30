"""Fine-tune native visual action chunks against the actual Cartesian teacher path."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import native_fk_loss, orchard_overview_panorama as optics
from .continuous_chunk import EXECUTE_STEPS,MAX_GAP_M
from .continuous_dataset import sha256
from .continuous_joint_observation import TCP_AND_JOINTS,JointLayout
from .continuous_smolvla import ACTION,OBS_LANGUAGE_ATTENTION_MASK,OBS_LANGUAGE_TOKENS
from .grounded_native_joint_actor import GroundedNativeJointVLA,SCHEMA
from .native_fk_loss import TrajectoryFK,trajectory_loss
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save
from .train_coordinate_free_orchard import Portable
from .train_native_joint_panorama import weighted
from .train_orchard_panorama import panorama_inputs

EARLY = frozenset(("launch","approach","curved_approach","correction_onset","correction_motion"))
CUSTODY = ("close","twist","carry","open","return")
SEED = 48124
JAW_CHANGE_M = .0015


def jaw_transition_loss(start_gap,clean,teacher):
    anchor = torch.as_tensor(start_gap,dtype=torch.float32,device=clean.device)[:,None]
    received = (clean[:,:EXECUTE_STEPS,6]+1.)*.5*MAX_GAP_M-anchor
    intended = (teacher[:,:EXECUTE_STEPS,6]+1.)*.5*MAX_GAP_M-anchor
    active = intended.abs()>=JAW_CHANGE_M
    unmet = F.relu(.85*intended.abs()-received*intended.sign())/MAX_GAP_M
    return (unmet.square()*active).sum()/active.sum().clamp_min(1)


def jaw_transition_indices(candidates,actions,state,direction):
    opening = (actions[candidates,:EXECUTE_STEPS,6]+1.)*.5*MAX_GAP_M
    delta = direction*(opening-state[candidates,7,None])
    return candidates[delta.max(axis=1)>=JAW_CHANGE_M]


def loss(model,kinematics,images,state,words,actions,weight):
    data = model.batch(images,state,words)
    data[ACTION] = torch.from_numpy(actions).to(model.actor.device)
    policy = model.policy
    core = policy.model
    target = policy.prepare_action(data)
    noise,t = core.sample_noise(target.shape,target.device),core.sample_time(len(images),target.device)
    predicted = []
    hook = core.action_out_proj.register_forward_hook(lambda _m,_i,v:predicted.append(v))
    try:
        with model.condition(images),model.actor.autocast():
            rgb,mask = policy.prepare_images(data)
            field_loss = core(rgb,mask,data[OBS_LANGUAGE_TOKENS],data[OBS_LANGUAGE_ATTENTION_MASK],
                policy.prepare_state(data),target,noise=noise,time=t)
    finally:
        hook.remove()
    if len(predicted)!=1 or predicted[0].shape!=target.shape:
        raise RuntimeError("Unexpected SmolVLA field shape")
    teacher = target[...,:7]
    correction = t[:,None,None]*(noise[...,:7]-teacher-predicted[0][...,:7].float())
    action_error = correction[:,:4]
    dq = F.huber_loss(action_error[...,:6].cumsum(dim=1),torch.zeros_like(action_error[...,:6]),delta=.2)
    grip = F.huber_loss(action_error[...,6],torch.zeros_like(action_error[...,6]),delta=.2)
    cart,advance = trajectory_loss(kinematics,state[:,8:],teacher+correction,teacher)
    jaw = jaw_transition_loss(state[:,7],teacher+correction,teacher)
    return field_loss[...,:7].float().mean()+.55*dq+.35*grip+weight*cart+.55*jaw, cart,advance,jaw


@torch.no_grad()
def compare(actor,data,validation):
    endpoint,aligned = [],[]
    actor.policy.eval()
    for k in range(0,len(validation),4):
        x,s,t,teacher = panorama_inputs(data,validation[k:k+4])
        decoded = np.asarray([row[0] for row in actor.predict_native(x,s,t,
                             generator=torch.Generator().manual_seed(48126+k))])
        actual = teacher[:,:4,:3].sum(1)
        offset = decoded[:,:4,:3].sum(1)
        step = np.linalg.norm(actual,axis=-1)
        endpoint.extend(1000.*np.linalg.norm(offset-actual,axis=-1))
        for reference,ours,n in zip(actual,offset,step,strict=True):
            if n>=.006:
                aligned.append(float(ours@reference/(n*n)))
    if not endpoint or not aligned:
        raise ValueError("The validation set does not confirm physical demonstration movement")
    return dict(legacy_projection_endpoint_mm=float(np.mean(endpoint)),moving_windows=len(aligned),
                median_signed_progress=float(np.median(aligned)),correct_direction_fraction=float(np.mean(np.asarray(aligned)>0.)))


def run(a):
    data = Portable(a.data,checked=True)
    native = read(a.labels)
    weights = read(a.fit)["results"][TCP_AND_JOINTS]
    if (Path(native["source_manifest"])!=a.data/"manifest.json" or weights["image_only_context"]!=SCHEMA
            or weights["mounted_urdf_sha256"]!=sha256(a.urdf) or data.doc["overview_panorama"]!=optics.document()):
        raise ValueError("Require exactly the existing grounded native geometry and genuine camera corpus")
    require_hashes(native["inputs"]|{weights["weights"]:weights["weights_sha256"]})
    with np.load(native["arrays"],allow_pickle=False) as file:
        actions,mask = file["labels"],file["eligible"]
    old,pan = [weighted(data.rows,mask,b) for b in (False,True)]
    early = np.asarray([i for i in pan[0] if data.rows[i]["stage"] in EARLY])
    stage = {s:np.asarray([i for i in pan[0] if data.rows[i]["stage"]==s]) for s in CUSTODY}
    stage_full_panorama = {s:len(ids) for s,ids in stage.items()}
    for s,direction in (("close",-1.),("open",1.)):
        active = jaw_transition_indices(stage[s],actions,data.state,direction)
        if len(active)>=10 and len({data.rows[i]["tree"] for i in active})>=3:
            stage[s] = active
        elif native.get("jaw_release_projection"):
            raise ValueError(f"The projected corpus lacks well-observed {s} transitions")
    # Rehearse measured full-task clips when the corresponding panorama stage is rare.
    for s,ids in stage.items():
        if len(ids)<10:
            fallback = [i for i in old[0] if data.rows[i]["stage"]==s
                        and data.rows[i]["scope"] in ("physical_complete","wide_full_task")]
            stage[s] = np.asarray([*ids,*fallback],dtype=int)
    if len(early)<100 or min(map(len,stage.values()))<10:
        raise ValueError("Keep adequate real approach, closure, detachment, carry, release and stow examples")
    valid = np.asarray([i for i,r in enumerate(data.rows) if r["split"]=="validation" and mask[i]])
    valid = valid[np.linspace(0,len(valid)-1,min(128,len(valid)),dtype=int)]
    model = GroundedNativeJointVLA(a.device,JointLayout.from_document(data.doc["layout"]),a.urdf)
    model.restore(Path(weights["weights"]))
    arm = TrajectoryFK(a.urdf).to(a.device)
    params = model.trainable()
    optimizer = torch.optim.AdamW(params,lr=a.lr)
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    initial = compare(model,data,valid)
    pins = fingerprints([a.data/"manifest.json",a.labels,a.fit,a.urdf,Path(__file__),Path(weights["weights"]),
                         Path(native_fk_loss.__file__)])
    a.output.mkdir(parents=True,exist_ok=False)
    save(a.output/"protocol.json",dict(inputs=pins,trajectory_weight=a.weight,steps=a.steps,lr=a.lr,
        panorama_custody_stage_counts=stage_full_panorama,custody_stage_counts={s:len(ids) for s,ids in stage.items()},
        scope="Offline measured teacher movement loss; VLA inputs, motion certification and action wire do not change."))
    print(json.dumps(dict(before=initial)),flush=True)
    early_by_tree = {tree:early[[data.rows[i]["tree"]==tree for i in early]]
                     for tree in sorted({data.rows[i]["tree"] for i in early})}
    for iteration in range(1,a.steps+1):
        early_trees = rng.choice(list(early_by_tree),2,replace=False)
        chosen = np.r_[rng.choice(old[0],p=old[1]),[rng.choice(early_by_tree[t]) for t in early_trees],
                       rng.choice(stage[CUSTODY[(iteration-1)%len(CUSTODY)]])]
        images,s,language,_ = panorama_inputs(data,chosen)
        model.policy.train()
        optimizer.zero_grad(set_to_none=True)
        train,cart,advance,jaw = loss(model,arm,images,s,language,actions[chosen],a.weight)
        if not bool(torch.isfinite(train)):
            raise RuntimeError("Nonfinite teacher trajectory loss")
        train.backward()
        torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
        optimizer.step()
        if iteration%10==0 or iteration==1:
            print(json.dumps(dict(step=iteration,loss=float(train.detach()),cartesian=float(cart.detach()),
                                  progress=float(advance.detach()),jaw_transition=float(jaw.detach()))),flush=True)
    path = a.output/"grounded_native_joint_flow.safetensors"
    model.checkpoint(path)
    model.restore(path)
    final = compare(model,data,valid)
    require_hashes(pins)
    result = weights|dict(weights=str(path),weights_sha256=sha256(path),trajectory_updates=a.steps,
                          trajectory_loss_weight=a.weight)
    save(a.output/"fit.json",dict(results={TCP_AND_JOINTS:result}))
    comparison = dict(before=initial,after=final,
                      scope="Projected older-camera observations only; no actual grip or tray claim.")
    save(a.output/"comparison.json",comparison)
    print(json.dumps(comparison),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","labels","fit","urdf","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--weight",type=float,default=.32)
    p.add_argument("--lr",type=float,default=2.e-5)
    p.add_argument("--steps",type=int,default=850)
    a = p.parse_args()
    if a.steps<1 or not 0.<=a.weight<=1. or a.lr<=0.:
        p.error("Expect a bounded learning objective and a positive fit")
    torch.set_num_threads(2)
    run(a)
