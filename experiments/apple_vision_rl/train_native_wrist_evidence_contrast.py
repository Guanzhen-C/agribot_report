"""Encourage the native jaw flow to use matched wrist evidence, not just arm pose."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import train_native_local_pinch_contrasts as complete,train_native_pinch_axis_harvest as pinch
from .continuous_chunk import EXECUTE_STEPS,MAX_GAP_M
from .continuous_smolvla import ACTION,OBS_LANGUAGE_ATTENTION_MASK,OBS_LANGUAGE_TOKENS
from .fit_continuous_launch_balance import PROMPT
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read


def counterfactual(images,state,actions):
    # All three samples keep their measured chassis view and arm state.
    ids=[0,0,1]
    x=images[ids].copy()
    x[1,0]=images[1,0]
    return x,state[ids],actions[ids]


def evidence_loss(clean,teacher,gap):
    width=lambda data:((data[:,:EXECUTE_STEPS,6]+1.)*(.5*MAX_GAP_M)).min(dim=1).values
    actual=width(clean)
    target=width(teacher)
    opening=torch.as_tensor(gap,device=clean.device,dtype=torch.float32)
    closure=(opening[0]-target[0]).clamp_min(0.)
    margin=(.30*closure).clamp(.00055,.0015)
    influence=F.relu(margin-(actual[1]-actual[0]))/.003
    close_error=F.relu(.84*closure-(opening[0]-actual[0]))/.003
    guarded_open=F.relu(opening[2]-actual[2]-.0008)/.003
    regrets=torch.stack([influence,close_error,guarded_open])
    return F.smooth_l1_loss(regrets,torch.zeros_like(regrets),beta=.5),influence


def flow(model,images,state,labels):
    x,s,y=counterfactual(images,state,labels)
    batch=model.batch(x,s,[PROMPT]*len(x))
    batch[ACTION]=torch.from_numpy(y).to(model.actor.device)
    policy,core=model.policy,model.policy.model
    desired=policy.prepare_action(batch)
    noise=core.sample_noise(desired[:1].shape,desired.device).repeat(3,1,1)
    time=(.986+.010*torch.rand(1,device=desired.device)).repeat(3)
    recorded=[]
    hook=core.action_out_proj.register_forward_hook(lambda _m,_i,x:recorded.append(x))
    try:
        with model.condition(x),model.actor.autocast():
            rgb,mask=policy.prepare_images(batch)
            loss=core(rgb,mask,batch[OBS_LANGUAGE_TOKENS],batch[OBS_LANGUAGE_ATTENTION_MASK],
                      policy.prepare_state(batch),desired,noise=noise,time=time)
    finally:
        hook.remove()
    if len(recorded)!=1 or recorded[0].shape!=desired.shape:
        raise RuntimeError("Expected native flow from the existing VLA model")
    teacher=desired[...,:7]
    clean=teacher+time[:,None,None]*(noise[...,:7]-teacher-recorded[0][...,:7].float())
    supervision,influence=evidence_loss(clean,teacher,s[:,7])
    # Never treat the mismatched picture as a demonstrated action target.
    fit=loss[[0,2],...,:7].float().mean()
    return .38*fit+.48*supervision,influence


def pairs(a):
    registered,trees,pins,get=pinch.enroll(a)
    original=read(a.data/"manifest.json")["rows"]
    sources={str(p):read(p)["rows"] for p in a.visited}

    def key(r):
        i=r["index"]
        return original[i]["tape"] if r["source"]=="portable" else sources[r["source"]][i]["proof"]

    candidates=defaultdict(list)
    for tree in trees:
        earlier={key(r):[] for r in registered["hold_open_and_align"][tree]}
        for r in registered["hold_open_and_align"][tree]:
            earlier[key(r)].append(r)
        selected=[]
        for ready in registered["close_when_aligned"][tree]:
            closely=[]
            for open_wrist in earlier.get(key(ready),[]):
                interval=(ready["time_ns"]-open_wrist["time_ns"])/1.e9
                if .40<=interval<=10. and ready["site"]==open_wrist["site"]:
                    pair_score=abs(open_wrist["distance_mm"]-ready["distance_mm"]-80.)
                    closely.append((pair_score,open_wrist))
            if closely:
                selected.append((ready,min(closely,key=lambda r:r[0])[1]))
        if selected:
            candidates[tree]=selected
    if len(candidates)<5 or sum(map(len,candidates.values()))<12:
        raise ValueError("Need same-real-tape contrasts across several trees, not different backgrounds")
    return candidates,get,pins|fingerprints([Path(__file__)])


def run(a):
    index,get,pins=pairs(a)
    tree=sorted(index)
    rng=np.random.default_rng(60304)
    original,save=pinch.full.wrist_flow,pinch.full.save
    step,updates=0,0

    def augmented(model,plant,images,state,text,actions):
        nonlocal step,updates
        regular,reserve=original(model,plant,images,state,text,actions)
        step+=1
        if step%8!=0:
            return regular,reserve
        fruit=index[tree[int(rng.integers(len(tree)))]]
        match=fruit[int(rng.integers(len(fruit)))]
        rgb,arm,commands=(np.stack(field) for field in zip(*(get(r) for r in match),strict=True))
        evidence,view=flow(model,rgb,arm,commands)
        updates+=1
        if updates==1 or updates%8==0:
            print(json.dumps(dict(view_contrast_at_step=step,view_shortfall=float(view.detach()))),flush=True)
        return regular+.70*evidence,reserve

    def sealed(path,doc):
        if path.name=="protocol.json":
            doc |= dict(inputs=doc["inputs"]|pins,same_tree_real_wrist_pairs={k:len(v) for k,v in index.items()},
                        artificial_view_only_used_to_test_information_in_flow=True)
        if path.name=="fit.json":
            require_hashes(pins)
            doc["results"][pinch.full.TCP_AND_JOINTS] |= dict(wrist_evidence_contrast_updates=updates)
        return save(path,doc)

    with patch.object(pinch.full,"wrist_flow",augmented),patch.object(pinch.full,"save",sealed):
        complete.run(a)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","labels","fit","branch","shift-evidence","urdf","wrist","axis","local-pinch","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--visited",type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--steps",type=int,default=384)
    p.add_argument("--lr",type=float,default=6.e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a=p.parse_args()
    if a.steps<1 or a.lr<=0.:
        p.error("Use a positive optimization schedule")
    torch.set_num_threads(2)
    run(a)
