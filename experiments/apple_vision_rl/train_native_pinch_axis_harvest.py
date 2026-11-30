"""Teach contact-frame wrist rotation and actual jaw timing in the same native VLA."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from . import train_tree_balanced_visited_harvest as balanced,train_native_wrist_reserve as full
from .build_native_pinch_axis_curriculum import SCHEMA
from .continuous_chunk import EXECUTE_STEPS,MAX_GAP_M
from .continuous_smolvla import ACTION,OBS_LANGUAGE_ATTENTION_MASK,OBS_LANGUAGE_TOKENS
from .fit_continuous_launch_balance import PROMPT
from .native_fk_loss import trajectory_loss
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read
from .train_orchard_panorama import panorama_inputs


GROUPS=("hold_open_and_align","close_when_aligned")


def axis_scores(rotation,reference):
    tool=(rotation[...,2]*reference[...,2]).sum(-1)
    jaws=(rotation[...,1]*reference[...,1]).sum(-1).square()
    return jaws,tool


def axis_cost(arm,observed,reference,prediction,teacher):
    q=torch.as_tensor(observed,device=prediction.device,dtype=torch.float32)
    ref=prediction.new_tensor(reference)
    start=axis_scores(arm(q)[1],ref)
    wanted=axis_scores(arm(arm.joints(q,teacher[:,:EXECUTE_STEPS])[:,-1])[1],ref)
    got=axis_scores(arm(arm.joints(q,prediction[:,:EXECUTE_STEPS])[:,-1])[1],ref)
    gain=F.relu(.80*(wanted[0][0]-start[0][0])-(got[0][0]-start[0][0]))/.18
    side=F.relu(wanted[1][0]-got[1][0]-.020)/.12
    stay=F.relu(wanted[0][1]-got[0][1]-.020)/.15
    terms=torch.stack([gain,side,stay])
    return F.smooth_l1_loss(terms,torch.zeros_like(terms),beta=.50)


def jaw_cost(clean,teacher,jaw_gap):
    gap=torch.as_tensor(jaw_gap,device=clean.device,dtype=torch.float32)
    minimum=lambda x:((x[:,:EXECUTE_STEPS,6]+1.)*(.5*MAX_GAP_M)).min(dim=1).values
    got=gap-minimum(clean)
    wanted=gap-minimum(teacher)
    premature=F.relu(got[0]-(wanted[0]+.0004).clamp_min(.0008))/.003
    insufficient=F.relu(.82*wanted[1]-got[1])/.003
    contrast=F.relu(.66*(wanted[1]-wanted[0])-(got[1]-got[0]))/.003
    e=torch.stack([premature,insufficient,contrast])
    return F.smooth_l1_loss(e,torch.zeros_like(e),beta=.50)


def flow(model,arm,images,state,labels,reference):
    packet=model.batch(images,state,[PROMPT]*len(images))
    packet[ACTION]=torch.tensor(labels,device=model.actor.device)
    policy,core=model.policy,model.policy.model
    teacher=policy.prepare_action(packet)
    noise=core.sample_noise(teacher[:1].shape,teacher.device).repeat(2,1,1)
    t=(.78+.20*torch.rand(1,device=teacher.device)).repeat(2)
    emissions=[]
    hook=core.action_out_proj.register_forward_hook(lambda _m,_a,x:emissions.append(x))
    try:
        with model.condition(images),model.actor.autocast():
            rgb,masks=policy.prepare_images(packet)
            velocity=core(rgb,masks,packet[OBS_LANGUAGE_TOKENS],packet[OBS_LANGUAGE_ATTENTION_MASK],
                          policy.prepare_state(packet),teacher,noise=noise,time=t)
    finally:
        hook.remove()
    if len(emissions)!=1 or emissions[0].shape!=teacher.shape:
        raise RuntimeError("Expected the original native seven-axis flow head")
    target=teacher[...,:7]
    clean=target+t[:,None,None]*(noise[...,:7]-target-emissions[0][...,:7].float())
    axis=axis_cost(arm,state[:,8:],reference,clean,target)
    jaw=jaw_cost(clean,target,state[:,7])
    shape=trajectory_loss(arm,state[:,8:],clean,target)[0]
    mimic=F.smooth_l1_loss(clean[:,:EXECUTE_STEPS],target[:,:EXECUTE_STEPS],beta=.2)
    total=.40*velocity[...,:7].float().mean()+.21*mimic+.24*shape+.34*axis+.43*jaw
    return total,axis,jaw


def enroll(a):
    document=read(a.axis)
    manifest=a.data/"manifest.json"
    pinned=document["inputs"]|fingerprints([a.axis,Path(__file__),manifest,a.urdf,a.labels])
    original=document["inputs"]
    require_hashes(pinned)
    if (document["schema"]!=SCHEMA or Path(document["manifest"])!=manifest or
            any(original.get(str(p))!=pinned[str(p)] for p in (manifest,a.urdf,a.labels)) or
            document["open_axis_error_at_least_35_deg"]<50):
        raise ValueError("The contact course must be signed to actual large wrist errors and the same plant")
    data=full.Portable(a.data,checked=True)
    forbidden={r["tree"] for r in data.rows if r["split"]!="train"}
    train={(r["tree"],r["site"]) for r in data.rows if r["split"]=="train"}
    archive={}
    for p in a.visited:
        doc=read(p)
        with np.load(doc["arrays"],allow_pickle=False) as f:
            archive[str(p)]=doc["rows"],(f["images"],f["state"],f["actions"])
    with np.load(read(a.labels)["arrays"],allow_pickle=False) as f:
        actions,eligible=f["labels"],f["eligible"]
    index=defaultdict(lambda:defaultdict(list))
    for r in document["rows"]:
        tree,site,i=r["tree"],r["site"],r["index"]
        if tree in forbidden or (tree,site) not in train:
            raise ValueError("Held site contamination in the jaw-axis curriculum")
        if r["source"]=="portable":
            actual=data.rows[i]
            if not eligible[i]:
                raise ValueError("The original trainer has not accepted this action")
        else:
            actual=archive[r["source"]][0][i]
        if (tree,site,r["time_ns"])!=(actual["tree"],actual["site"],actual["time_ns"]):
            raise ValueError("Camera, joints, evidence and course must refer to the exact same training example")
        index[r["kind"]][tree].append(r)
    common=sorted(set(index[GROUPS[0]])&set(index[GROUPS[1]]))
    if len(common)<6:
        raise ValueError("An orientation-vs-closure contrast needs substantial within-tree coverage")

    def example(r):
        i=r["index"]
        if r["source"]=="portable":
            x,s,_t,_u=panorama_inputs(data,np.array([i]))
            return x[0],s[0],actions[i]
        return tuple(value[i] for value in archive[r["source"]][1])

    return index,common,pinned,example


def run(a):
    register,trees,inputs,get=enroll(a)
    sampler=np.random.default_rng(59293)
    normal,save=full.wrist_flow,full.save
    calls,updates=0,0

    def augmented(model,arm,images,state,text,labels):
        nonlocal calls,updates
        loss,reserve=normal(model,arm,images,state,text,labels)
        calls+=1
        if calls%4!=2:
            return loss,reserve
        tree=trees[int(sampler.integers(len(trees)))]
        group=[register[k][tree] for k in GROUPS]
        row=[r[int(sampler.integers(len(r)))] for r in group]
        rgb,motion,native=(np.stack(v) for v in zip(*(get(x) for x in row),strict=True))
        reference=Rotation.from_quat([r["reference_rotation_xyzw"] for r in row]).as_matrix()
        value,rotation,jaw=flow(model,arm,rgb,motion,native,reference)
        updates+=1
        if updates==1 or updates%10==0:
            print(json.dumps(dict(axis_step=calls,contact_rotation_loss=float(rotation.detach()),
                                  contact_jaw_loss=float(jaw.detach()))),flush=True)
        return loss+.85*value,reserve

    def signed(path,doc):
        if path.name=="protocol.json":
            doc |= dict(pinch_axis_course=SCHEMA,pinch_same_tree_contrasts=trees,
                        inputs=doc["inputs"]|inputs,pinch_supervision_not_actor_input=True)
        if path.name=="fit.json":
            require_hashes(inputs)
            doc["results"][full.TCP_AND_JOINTS] |= dict(pinch_axis_course=SCHEMA,pinch_axis_updates=updates)
        return save(path,doc)

    with patch.object(full,"wrist_flow",augmented),patch.object(full,"save",signed):
        balanced.run(a)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","labels","fit","branch","shift-evidence","urdf","wrist","axis","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--visited",type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--steps",type=int,default=520)
    p.add_argument("--lr",type=float,default=9.e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a=p.parse_args()
    if a.steps<1 or a.lr<=0.:
        p.error("A positive optimization schedule is required")
    torch.set_num_threads(2)
    run(a)
