"""Rehearse physical off-target-to-tray demonstrations in the full-task VLA."""

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import train_native_wrist_reserve as full
from .continuous_chunk import EXECUTE_STEPS,HORIZON
from .continuous_smolvla import ACTION,OBS_LANGUAGE_ATTENTION_MASK,OBS_LANGUAGE_TOKENS
from .export_visited_harvest_training import SCHEMA
from .fit_continuous_launch_balance import PROMPT
from .native_fk_loss import trajectory_loss
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read
from .train_grounded_trajectory import jaw_transition_loss
from .wrist_conditioned_native_actor import SCHEMA as MODEL_SCHEMA,WristConditionedNativeVLA


STAGES=("approach_recovery","close","twist","carry","open","return")
SCHEDULE=("close","twist","carry","open","return","carry")


def orientation_progress(initial,teacher,prediction):
    objective=(teacher-initial).flatten(start_dim=1)
    path=(prediction-initial).flatten(start_dim=1)
    scale=objective.square().sum(-1)
    real=scale>.045**2
    taken=(objective*path).sum(-1)/scale.clamp_min(.045**2)
    cost=F.smooth_l1_loss(F.relu(.68-taken),torch.zeros_like(taken),beta=.5,reduction="none")
    return (cost*real).sum()/real.sum().clamp_min(1)


def physical_flow(model,plant,rgb,state,labels):
    data=model.batch(rgb,state,[PROMPT]*len(rgb))
    data[ACTION]=torch.from_numpy(labels).to(model.actor.device)
    policy,core=model.policy,model.policy.model
    teacher=policy.prepare_action(data)
    noise=core.sample_noise(teacher.shape,teacher.device)
    t=.76+.20*torch.rand(len(rgb),device=teacher.device)
    output=[]
    hook=core.action_out_proj.register_forward_hook(lambda _m,_i,out:output.append(out))
    try:
        with model.condition(rgb),model.actor.autocast():
            pixels,masks=policy.prepare_images(data)
            flow=core(pixels,masks,data[OBS_LANGUAGE_TOKENS],data[OBS_LANGUAGE_ATTENTION_MASK],
                      policy.prepare_state(data),teacher,noise=noise,time=t)
    finally:
        hook.remove()
    if len(output)!=1 or output[0].shape!=teacher.shape:
        raise RuntimeError("The stock continuous motor-velocity field changed")
    target=teacher[...,:7]
    clean=target+t[:,None,None]*(noise[...,:7]-target-output[0][...,:7].float())
    geometry,_=trajectory_loss(plant,state[:,8:],clean,target)
    q=torch.as_tensor(state[:,8:],device=clean.device,dtype=torch.float32)
    _,initial=plant(q)
    _,expected=plant(plant.joints(q,target[:,:EXECUTE_STEPS])[:,-1])
    _,actual=plant(plant.joints(q,clean[:,:EXECUTE_STEPS])[:,-1])
    rotation=orientation_progress(initial[:1],expected[:1],actual[:1])
    jaw=jaw_transition_loss(state[:,7],clean,target)
    error=(clean-target)[:,:EXECUTE_STEPS]
    shape=F.smooth_l1_loss(error,torch.zeros_like(error),beta=.20)
    overall=.45*flow[...,:7].float().mean()+.36*shape+.39*geometry+.28*rotation+.65*jaw
    return overall,dict(geometry=geometry,rotation=rotation,jaw=jaw)


def enroll(a):
    manifest=a.data/"manifest.json"
    curriculum=read(manifest)
    valid={(r["tree"],r["site"]) for r in curriculum["rows"] if r["split"]=="train"}
    held={r["tree"] for r in curriculum["rows"] if r["split"]!="train"}
    by_stage=defaultdict(lambda:defaultdict(list))
    archives,pins,unique=[],fingerprints([a.fit,manifest,a.urdf,Path(__file__)]),set()
    for k,review in enumerate(a.visited):
        d=read(review)
        if (d["schema"]!=SCHEMA or d["inputs"].get(str(manifest))!=pins[str(manifest)]
                or d["inputs"].get(str(a.urdf))!=pins[str(a.urdf)]):
            raise ValueError("The measured data were not signed to the exact arm and training split")
        require_hashes(d["inputs"])
        pins|=d["inputs"]|fingerprints([review])
        with np.load(d["arrays"],allow_pickle=False) as blob:
            images,state,labels=(blob[f] for f in ("images","state","actions"))
        n=len(d["rows"])
        if (images.shape,state.shape,labels.shape)!=((n,2,3,256,256),(n,14),(n,HORIZON,7)) or images.dtype!=np.uint8:
            raise ValueError("The native motion and the measured views do not align")
        for i,r in enumerate(d["rows"]):
            key=(r["proof"],r["time_ns"])
            if (r["tree"] in held or (r["tree"],r["site"]) not in valid or r["stage"] not in STAGES or key in unique):
                raise ValueError("No duplicate, synthetic or held-out recovery may enter training")
            unique.add(key)
            if r["stage"]=="approach_recovery":
                speed=np.max(np.abs(labels[i,:EXECUTE_STEPS,:6].cumsum(0)))
                if speed<.06:
                    continue
            by_stage[r["stage"]][r["proof"]].append((k,i))
        archives.append((images,state,labels))
    if (set(by_stage)!=set(STAGES) or len(by_stage["approach_recovery"])<2 or
            sum(map(len,by_stage["approach_recovery"].values()))<80):
        raise ValueError("Need physically moving corrections from at least two genuinely different starts")
    return by_stage,archives,pins


def run(a):
    origin=read(a.fit)["results"][full.TCP_AND_JOINTS]
    if origin.get("wrist_readiness_context")!=MODEL_SCHEMA:
        raise ValueError("Retain the signed full-course model and both calibrated camera contexts")
    bank,arrays,pins=enroll(a)
    old_flow,old_save=full.wrist_flow,full.save
    rng=np.random.default_rng(57478)
    steps,updates=0,0
    counts=Counter()

    def augmented(model,arm,images,state,text,labels):
        nonlocal steps,updates
        old,inward=old_flow(model,arm,images,state,text,labels)
        steps+=1
        if not steps%2:
            return old,inward
        custody=SCHEDULE[updates%len(SCHEDULE)]
        batch=[]
        for stage in ("approach_recovery",custody):
            k,i=full.stock.choose(rng,bank[stage])
            batch.append([x[i] for x in arrays[k]])
            counts[stage]+=1
        others,metrics=physical_flow(model,arm,*(np.stack(v) for v in zip(*batch,strict=True)))
        updates+=1
        if updates==1 or updates%10==0:
            print(json.dumps(dict(recovery_step=steps,recovery_loss=float(others.detach()),
                **{k:float(v.detach()) for k,v in metrics.items()})),flush=True)
        return old+.78*others,inward

    def record(path,doc):
        if path.name=="protocol.json":
            doc |= dict(visited_recovery=SCHEMA,visited_schedule="two extra rows on alternating native updates",
                inputs=doc["inputs"]|pins,counts={s:sum(map(len,v.values())) for s,v in bank.items()})
        if path.name=="fit.json":
            require_hashes(pins)
            doc["results"][full.TCP_AND_JOINTS] |= dict(visited_recovery=SCHEMA,visited_updates=updates,
                visited_balanced_counts=dict(counts),new_run_starts=len(bank["approach_recovery"]))
        return old_save(path,doc)

    with (patch.object(full,"wrist_flow",augmented),patch.object(full,"save",record),
          patch.object(full,"GroundedNativeJointVLA",WristConditionedNativeVLA)):
        full.train(a)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","labels","fit","branch","shift-evidence","urdf","wrist","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--visited",type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--steps",type=int,default=520)
    p.add_argument("--lr",type=float,default=9.e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a=p.parse_args()
    if a.steps<=0 or a.lr<=0.:
        p.error("Require a bounded, positive optimization schedule")
    torch.set_num_threads(2)
    run(a)
