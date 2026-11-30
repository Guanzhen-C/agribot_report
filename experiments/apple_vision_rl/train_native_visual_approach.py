"""Train the original VLA to acquire and align the wrist view from measured demonstrations."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import train_native_wrist_reserve as whole
from .build_visible_wrist_approach import SCHEMA
from .continuous_chunk import EXECUTE_STEPS
from .continuous_smolvla import ACTION,OBS_LANGUAGE_ATTENTION_MASK,OBS_LANGUAGE_TOKENS
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read
from .parked_scene import CAMERA,TCP,wrist_orientation_in_shell
from .train_orchard_panorama import panorama_inputs
from .wrist_conditioned_native_actor import SCHEMA as MODEL_SCHEMA,WristConditionedNativeVLA


def geometry(location,attitude,reference):
    offset=location.new_tensor(CAMERA-TCP)
    axis=location.new_tensor(wrist_orientation_in_shell().as_matrix()[:,0])
    center=location+attitude@offset
    beam=F.normalize(reference-center,dim=-1,eps=.005)
    return torch.linalg.vector_norm(reference-location,dim=-1),(beam*(attitude@axis)).sum(-1)


def deficit(given,wanted,scale,floor):
    active=wanted>floor
    d=F.relu(.75*wanted-given)/scale
    return (F.smooth_l1_loss(d,torch.zeros_like(d),beta=.5,reduction="none")*active).sum()/active.sum().clamp_min(1)


def course(arm,observed,reference,predicted,teacher):
    q=torch.as_tensor(observed,device=predicted.device,dtype=torch.float32)
    goal=predicted.new_tensor(reference)
    start=geometry(*arm(q),goal)
    wanted=geometry(*arm(arm.joints(q,teacher[:,:EXECUTE_STEPS])[:,-1]),goal)
    got=geometry(*arm(arm.joints(q,predicted[:,:EXECUTE_STEPS])[:,-1]),goal)
    aim=deficit(got[1]-start[1],wanted[1]-start[1],.09,.004)
    distance=deficit(start[0]-got[0],start[0]-wanted[0],.035,.004)
    return aim,distance


def visual_flow(model,arm,images,state,text,labels,contact):
    packet=model.batch(images,state,text)
    packet[ACTION]=torch.from_numpy(labels).to(model.actor.device)
    policy,core=model.policy,model.policy.model
    teacher=policy.prepare_action(packet)
    noise=core.sample_noise(teacher.shape,teacher.device)
    time=.80+.18*torch.rand(len(images),device=teacher.device)
    fields=[]
    tap=core.action_out_proj.register_forward_hook(lambda _m,_a,x:fields.append(x))
    try:
        with model.condition(images),model.actor.autocast():
            rgb,mask=policy.prepare_images(packet)
            flow=core(rgb,mask,packet[OBS_LANGUAGE_TOKENS],packet[OBS_LANGUAGE_ATTENTION_MASK],
                policy.prepare_state(packet),teacher,noise=noise,time=time)
    finally:
        tap.remove()
    if len(fields)!=1 or fields[0].shape!=teacher.shape:
        raise RuntimeError("Require the original joint flow field and exact training actuator weights")
    desired=teacher[...,:7]
    clean=desired+time[:,None,None]*(noise[...,:7]-desired-fields[0][...,:7].float())
    aim,distance=course(arm,state[:,8:],contact,clean,desired)
    imitation=F.smooth_l1_loss(clean[:,:EXECUTE_STEPS],desired[:,:EXECUTE_STEPS],beta=.2)
    open_jaw=F.relu(desired[:,:EXECUTE_STEPS,6]-clean[:,:EXECUTE_STEPS,6]-.075).square().mean()
    total=.30*flow[...,:7].float().mean()+.28*imitation+.40*aim+.34*distance+.12*open_jaw
    return total,dict(aim=aim,range=distance,open_jaw=open_jaw)


def run(a):
    manifest=a.data/"manifest.json"
    model=read(a.fit)["results"][whole.TCP_AND_JOINTS]
    receipt=read(a.approach)
    if (model.get("wrist_readiness_context")!=MODEL_SCHEMA or receipt["schema"]!=SCHEMA or
            Path(receipt["manifest"])!=manifest or receipt["inputs"].get(str(a.labels))!=whole.sha256(a.labels)):
        raise ValueError("Require corresponding real optics supervision and the signed full-task VLA")
    pins=receipt["inputs"]|fingerprints([a.approach,a.fit,Path(__file__),Path(WristConditionedNativeVLA.condition.__code__.co_filename)])
    require_hashes(pins)
    data=whole.Portable(a.data,checked=True)
    with np.load(read(a.labels)["arrays"],allow_pickle=False) as bank:
        actions,eligible=bank["labels"],bank["eligible"]
    held={r["tree"] for r in data.rows if r["split"]!="train"}
    courses=defaultdict(lambda:defaultdict(list))
    for r in receipt["rows"]:
        i=r["index"]
        row=data.rows[i]
        identity=(r["tape"],r["tree"],r["time_ns"])
        if row["tree"] in held or not eligible[i] or identity!=(row["tape"],row["tree"],row["time_ns"]):
            raise ValueError("Every physical approach must be original, causal and confined to its training tree")
        courses[r["kind"]][r["tree"]].append(r)
    if set(courses)!={"acquire","align"}:
        raise ValueError("Train both before and after the wrist has reached the fruit's general direction")
    rng=np.random.default_rng(56364)
    reserve_flow,save=whole.wrist_flow,whole.save
    updates=0

    def augmented(actor,arm,images,state,text,labels):
        nonlocal updates
        base,inward=reserve_flow(actor,arm,images,state,text,labels)
        examples=[whole.stock.choose(rng,courses[k]) for k in ("acquire","align")]
        indices=np.array([r["index"] for r in examples],dtype=int)
        x,s,instructions,_=panorama_inputs(data,indices)
        contact=np.asarray([r["point_from_later_observed_grip"] for r in examples],dtype=np.float32)
        extra,measures=visual_flow(actor,arm,x,s,instructions,actions[indices],contact)
        updates+=1
        if updates==1 or updates%10==0:
            print(json.dumps(dict(visual_step=updates,**{k:float(v.detach()) for k,v in measures.items()})),flush=True)
        return base+.95*extra,inward

    def signed(path,doc):
        if path.name=="protocol.json":
            doc |= dict(visual_approach=SCHEMA,curriculum=receipt["counts"],tree_counts=receipt["trees"],
                inputs=doc["inputs"]|pins,input_contract_unchanged=True)
        if path.name=="fit.json":
            require_hashes(pins)
            doc["results"][whole.TCP_AND_JOINTS] |= dict(visual_approach=SCHEMA,visual_approach_updates=updates)
        return save(path,doc)

    with (patch.object(whole,"wrist_flow",augmented),patch.object(whole,"save",signed),
          patch.object(whole,"GroundedNativeJointVLA",WristConditionedNativeVLA)):
        whole.train(a)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","labels","fit","branch","shift-evidence","urdf","wrist","approach","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--steps",type=int,default=480)
    p.add_argument("--lr",type=float,default=1.e-5)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a=p.parse_args()
    if a.steps<=0 or a.lr<=0.:
        p.error("Use a positive bounded optimization schedule")
    torch.set_num_threads(2)
    run(a)
