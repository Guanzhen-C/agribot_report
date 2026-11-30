"""Train the native flow actor on shifted demonstrations and checked branch alternatives."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .continuous_dataset import sha256
from .continuous_joint_observation import JointLayout,TCP_AND_JOINTS
from .continuous_smolvla import ACTION,OBS_LANGUAGE_ATTENTION_MASK,OBS_LANGUAGE_TOKENS
from .grounded_native_joint_actor import GroundedNativeJointVLA,SCHEMA
from .native_fk_loss import TrajectoryFK,trajectory_loss
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save
from .train_coordinate_free_orchard import Portable
from .train_grounded_trajectory import EARLY,compare,jaw_transition_indices,jaw_transition_loss
from .train_native_branch_preference import branch_loss,preferences
from .train_native_joint_panorama import weighted
from .train_orchard_panorama import panorama_inputs


SEED = 50532
SCHEDULE = ("close","twist","close","carry","open","return")


def conditioned_loss(model,arm,images,state,words,labels,negative,through,branch_weight):
    data = model.batch(images,state,words)
    data[ACTION] = torch.from_numpy(labels).to(model.actor.device)
    policy = model.policy
    core = policy.model
    target = policy.prepare_action(data)
    noise,t = core.sample_noise(target.shape,target.device),core.sample_time(len(images),target.device)
    field = []
    hook = core.action_out_proj.register_forward_hook(lambda _m,_i,v:field.append(v))
    try:
        with model.condition(images),model.actor.autocast():
            rgb,masks = policy.prepare_images(data)
            flow = core(rgb,masks,data[OBS_LANGUAGE_TOKENS],data[OBS_LANGUAGE_ATTENTION_MASK],
                        policy.prepare_state(data),target,noise=noise,time=t)
    finally:
        hook.remove()
    if len(field)!=1 or field[0].shape!=target.shape or not 1<=through<=4:
        raise RuntimeError("Native flow action field or signed branch prefix changed")
    teacher = target[...,:7]
    error = t[:,None,None]*(noise[...,:7]-teacher-field[0][...,:7].float())
    clean = teacher+error
    early = error[:,:4]
    joints = early[...,:6].cumsum(dim=1)
    joint_loss = F.huber_loss(joints,torch.zeros_like(joints),delta=.2)
    jaw_loss = F.huber_loss(early[...,6],torch.zeros_like(early[...,6]),delta=.2)
    geometry,progress = trajectory_loss(arm,state[:,8:],clean,teacher)
    motion = jaw_transition_loss(state[:,7],clean,teacher)
    branch = branch_loss(clean[-1],teacher[-1],torch.from_numpy(negative).to(teacher),through)
    total = flow[...,:7].float().mean()+.55*joint_loss+.35*jaw_loss+.32*geometry+.55*motion+branch_weight*branch
    return total,dict(geometric=geometry,progress=progress,jaw_transition=motion,branch_penalty=branch)


def pools(data, eligible, actions, witness):
    _,panorama = [weighted(data.rows,eligible,v) for v in (False,True)]
    tapes = {r["recording"] for r in witness["pose_shift_recordings"]}
    altered, custody = defaultdict(list),{}
    for i in panorama[0]:
        row = data.rows[i]
        if row["tape"] in tapes and row["stage"] in EARLY:
            altered[row["tree"]].append(i)
    if len(altered)<2 or sum(map(len,altered.values()))<100:
        raise ValueError("Require two verified shifted orchard views that include actual approach")
    for stage in set(SCHEDULE):
        ids = np.asarray([i for i in panorama[0] if data.rows[i]["stage"]==stage],dtype=int)
        if stage in ("close","open"):
            ids = jaw_transition_indices(ids,actions,data.state,-1. if stage=="close" else 1.)
        by_tree = defaultdict(list)
        for i in ids:
            by_tree[data.rows[i]["tree"]].append(i)
        if len(ids)<10 or len(by_tree)<3:
            raise ValueError(f"Do not train on one fruit or static posture for {stage}")
        custody[stage] = by_tree
    return altered,custody


def choose(rng,by_tree):
    trees = sorted(by_tree)
    tree = trees[int(rng.integers(len(trees)))]
    return by_tree[tree][int(rng.integers(len(by_tree[tree])))]


def recovery_pool(data,eligible,witness):
    registered = {r["recording"]:r["tree"] for r in witness["correction_recordings"]}
    result = defaultdict(list)
    held = {r["tree"] for r in data.rows if r["split"]!="train"}
    for i,row in enumerate(data.rows):
        tape = row["tape"]
        if tape not in registered:
            continue
        if (row["split"]!="train" or row["tree"] in held or row["tree"]!=registered[tape]
                or row["stage"] not in ("correction_onset","correction_motion")):
            raise ValueError("A correction cannot set a validation tree, stow, or claim successful fruit handling")
        if eligible[i]:
            result[row["tree"]].append(i)
    if len(result)<2 or sum(map(len,result.values()))<150:
        raise ValueError("Need substantial real correction motion from two trees after native feasibility screening")
    return result


def run(a):
    data = Portable(a.data,checked=True)
    witness,receipts,starting = read(a.shift_evidence),read(a.labels),read(a.fit)["results"][TCP_AND_JOINTS]
    if (Path(receipts["source_manifest"])!=a.data/"manifest.json" or starting.get("image_only_context")!=SCHEMA
            or starting["mounted_urdf_sha256"]!=sha256(a.urdf) or not witness["pose_shift_recordings"]):
        raise ValueError("Use the frozen measured shifted views with the existing grounded native geometry")
    pins = receipts["inputs"]|witness["inputs"]|{starting["weights"]:starting["weights_sha256"]}
    pins |= fingerprints([a.data/"manifest.json",a.labels,a.fit,a.urdf,a.shift_evidence,Path(__file__)])
    require_hashes(pins)
    with np.load(receipts["arrays"],allow_pickle=False) as src:
        actions,eligible = src["labels"],src["eligible"]
    altered,custody = pools(data,eligible,actions,witness)
    corrected = recovery_pool(data,eligible,witness) if a.recovery_mix else None
    branches,signed = preferences(a.branch,data.rows,eligible,actions)
    old,old_weights = weighted(data.rows,eligible,False)
    pins |= signed
    valid = np.asarray([i for i,row in enumerate(data.rows) if row["split"]=="validation" and eligible[i]])
    valid = valid[np.linspace(0,len(valid)-1,min(len(valid),128),dtype=int)]
    model = GroundedNativeJointVLA(a.device,JointLayout.from_document(data.doc["layout"]),a.urdf)
    model.restore(Path(starting["weights"]))
    plant = TrajectoryFK(a.urdf).to(a.device)
    params = model.trainable()
    opt = torch.optim.AdamW(params,lr=a.lr)
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    initial = compare(model,data,valid)
    a.output.mkdir(parents=True,exist_ok=False)
    save(a.output/"protocol.json",dict(inputs=pins,seed=SEED,steps=a.steps,branch_weight=a.branch_weight,
        shifted_by_tree={k:len(v) for k,v in altered.items()},branch_pairs_by_tree={k:len(v) for k,v in branches.items()},
        recovery_mix=a.recovery_mix,recovery_by_tree={k:len(v) for k,v in (corrected or {}).items()},
        custody_trees={k:len(v) for k,v in custody.items()},scope="No tree pose, stage or branch identity at runtime. "
        "Branch alternatives were rejected in the original planning scene and never dispatched."))
    for step in range(1,a.steps+1):
        row,through,wrong = choose(rng,branches)
        staged = SCHEDULE[(step-1)%len(SCHEDULE)]
        use_recovery = corrected is not None and rng.random()<a.recovery_mix
        approach = corrected if use_recovery else altered
        index = np.r_[rng.choice(old,p=old_weights),choose(rng,approach),choose(rng,custody[staged]),row]
        images,state,words,_ = panorama_inputs(data,index)
        model.policy.train()
        opt.zero_grad(set_to_none=True)
        loss,metrics = conditioned_loss(model,plant,images,state,words,actions[index],wrong,through,a.branch_weight)
        if not bool(torch.isfinite(loss)):
            raise ValueError("Nonfinite geometry and branch-conditioned supervision")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
        opt.step()
        if step==1 or step%10==0:
            print(json.dumps(dict(step=step,loss=float(loss.detach()),recovery_sample=use_recovery,
                             **{k:float(x.detach()) for k,x in metrics.items()})),flush=True)
    output = a.output/"grounded_native_joint_flow.safetensors"
    model.checkpoint(output)
    model.restore(output)
    final = compare(model,data,valid)
    require_hashes(pins)
    save(a.output/"fit.json",dict(results={TCP_AND_JOINTS:starting|dict(weights=str(output),weights_sha256=sha256(output),
         shifted_updates=a.steps,shifted_training_trees=len(altered),branch_weight=a.branch_weight,
         recovery_mix=a.recovery_mix,recovery_training_trees=len(corrected or {}))}))
    save(a.output/"comparison.json",dict(before=initial,after=final,scope="Offline only; does not establish physical grasp or route completion."))
    print(json.dumps(dict(before=initial,after=final)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","labels","fit","branch","shift-evidence","urdf","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--lr",type=float,default=1.6e-5)
    p.add_argument("--branch-weight",type=float,default=.45)
    p.add_argument("--recovery-mix",type=float,default=0.)
    p.add_argument("--steps",type=int,default=900)
    args = p.parse_args()
    if args.steps<1 or args.lr<=0. or not 0.<args.branch_weight<=1. or not 0.<=args.recovery_mix<=.75:
        p.error("Use a positive bounded learning schedule")
    torch.set_num_threads(2)
    run(args)
