"""Train a tree-balanced contextual view policy from measured paired interventions."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_pregrasp_pairs import CHOICES, SCHEMA
from .orchard_pregrasp_scores import SCORED


FIT = "offline-tree-separated-view-value-v1"
LEARNERS = ("scores_only", "scores_rgbd")
TEMPERATURES = (.65, 1., 1.45, 2.3)
SEEDS = (43, 143, 243)
SECONDS_COST = .075
PAIR_WEIGHT = .35
UPDATES = 130


def freeze(root):
    a=root/"protocol.json"
    d=read(a)
    require_hashes(d["inputs"])
    if d["schema"]!=SCHEMA:
        raise ValueError("Freeze against the actual new acquisition cohort")
    save(root/"learning_protocol.json",dict(schema=FIT,view_choices=list(CHOICES),pregrasp_margin=.12,
        inputs=fingerprints([a,Path(__file__),Path(__file__).with_name("orchard_pregrasp_scores.py")]),
        train_trees=d["partitions"]["train"],calibration_trees=d["partitions"]["calibration"],test_trees=d["partitions"]["test"],
        learners=list(LEARNERS),seeds=list(SEEDS),epochs=UPDATES,seconds_cost=SECONDS_COST,pair_weight=PAIR_WEIGHT,
        temperatures=list(TEMPERATURES),decision="max(E[two original ADVANCE approvals] - time cost, zero for no retry)",
        evaluation="Tree-weighted held-out observed action outcomes and measured time. Report all captured and original uncertain only."))


def first_features(row,mode):
    from vla_wire import CROP, DEPTH_ROI

    f=row["first"]
    value=[*f["scores"],f["margin"]]
    if mode=="scores_only":
        return np.asarray(value,dtype=np.float32)
    if mode!="scores_rgbd":
        raise ValueError("Undeclared model inputs")
    with np.load(row["initial"]["path"],allow_pickle=False) as data:
        depth=data["wrist_depth_m"][DEPTH_ROI]
        color=data["wrist_rgb"][CROP].astype(np.float32)/255.
        for slab in np.array_split(depth,3,axis=0):
            for cell in np.array_split(slab,3,axis=1):
                near=cell[(cell>.075)&(cell<.18)&np.isfinite(cell)]
                value.extend((len(near)/cell.size,float((.18-near.mean())/.105) if len(near) else 0.))
        for slab in np.array_split(color,3,axis=0):
            for cell in np.array_split(slab,3,axis=1):
                r,g,b=cell.transpose(2,0,1)
                value.extend((float(cell.mean()),float((r-np.maximum(g,b)).mean())))
        # No fruit identity, simulator state, future image, raw context offset or tree coordinates.
        q=np.asarray(data["tcp_in_base"][3:])
        value.extend(q if q[-1]>=0 else -q)
    answer=np.asarray(value,dtype=np.float32)
    if not np.isfinite(answer).all():
        raise ValueError("Context features must come from finite pre-action measurements")
    return answer


def tree_weights(rows):
    keys=Counter(r["tree"] for r in rows)
    w=np.array([1./keys[r["tree"]] for r in rows],dtype=np.float32)
    return w/w.sum() if len(w) else w


def labels(rows):
    return np.asarray([[r["options"][a]["accepted_pair"] for a in CHOICES] for r in rows],np.float32)


def train(rows,mode):
    import torch
    from torch import nn
    from torch.nn import functional as F

    matrix=np.stack([first_features(r,mode) for r in rows])
    weight=tree_weights(rows)
    center=np.average(matrix,axis=0,weights=weight)
    scale=np.maximum(np.sqrt(np.average((matrix-center)**2,axis=0,weights=weight)),.1)
    x=torch.from_numpy(np.clip((matrix-center)/scale,-5.,5.))
    y=torch.from_numpy(labels(rows))
    observed=torch.from_numpy(weight)
    relation=y[:,1]-y[:,0]
    mask=relation!=0.
    trained=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        head=nn.Sequential(nn.Linear(x.shape[1],12),nn.Tanh(),nn.Linear(12,2))
        fit=torch.optim.AdamW(head.parameters(),lr=.012,weight_decay=.03)
        for _ in range(UPDATES):
            z=head(x)
            bce=(F.binary_cross_entropy_with_logits(z,y,reduction="none").mean(1)*observed).sum()
            loss=bce
            if mask.any():
                ranking=F.softplus(-(z[mask,1]-z[mask,0])*relation[mask])
                loss=loss+PAIR_WEIGHT*(ranking*observed[mask]).sum()/observed[mask].sum()
            fit.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
            fit.step()
        trained.append(head.eval())
    return trained,center,scale


def predict(heads,center,scale,rows,mode,temperature):
    import torch

    matrix=np.stack([first_features(r,mode) for r in rows])
    x=torch.from_numpy(np.clip((matrix-center)/scale,-5.,5.))
    with torch.no_grad():
        return np.mean([torch.sigmoid(model(x)/temperature).numpy() for model in heads],axis=0)


def decision(p,costs):
    if len(p)!=len(CHOICES) or len(costs)!=len(CHOICES) or any(not 0<=v<=1 for v in p) or any(
            not math.isfinite(t) or t<0 for t in costs):
        raise ValueError("Use only probabilities and preplanned nonnegative observation costs")
    utility=[float(q-SECONDS_COST*t) for q,t in zip(p,costs,strict=True)]
    index=int(np.argmax(utility))
    return CHOICES[index] if utility[index]>0 else "stop"


def result(row,choice):
    if choice=="stop":
        return dict(action=choice,legal=False,time_s=0.,utility=0.)
    option=row["options"][choice]
    legal=bool(option["accepted_pair"])
    sec=option["measured_s"]
    return dict(action=choice,legal=legal,time_s=sec,utility=float(legal)-SECONDS_COST*sec)


def stats(rows,traces):
    w=tree_weights(rows)
    n=len(rows)
    if not n:
        return dict(cases=0,trees=0)
    return dict(cases=n,trees=len({r["tree"] for r in rows}),
        choices=dict(Counter(v["action"] for v in traces)),admissible=sum(t["legal"] for t in traces),
        simulated_seconds=float(np.mean([t["time_s"] for t in traces])),
        tree_weighted_utility=float(w@np.array([t["utility"] for t in traces])),
        tree_weighted_approval=float(w@np.array([t["legal"] for t in traces])),
        per_tree={tree:float(np.mean([out["utility"] for r,out in zip(rows,traces,strict=True) if r["tree"]==tree]))
                  for tree in sorted({r["tree"] for r in rows})})


def fit(root,scored,out):
    import torch

    torch.set_num_threads(2)
    registration=root/"learning_protocol.json"
    data=read(scored)
    lock=read(registration)
    require_hashes(lock["inputs"]|data["inputs"])
    if (data["schema"]!=SCORED or lock["schema"]!=FIT or
            any(data["folds"][p]!=lock[p+"_trees"] for p in ("train","calibration","test"))):
        raise ValueError("The scored options and original tree registration differ")
    signed=lock["inputs"]|data["inputs"]|fingerprints([scored,registration,Path(__file__)])
    if any(r["tree"] not in data["folds"][r["fold"]] for r in data["rows"]):
        raise ValueError("One tree has crossed train, calibration or test")
    train_rows=[x for x in data["rows"] if x["fold"]=="train"]
    cal=[x for x in data["rows"] if x["fold"]=="calibration"]
    test=[x for x in data["rows"] if x["fold"]=="test"]
    if any(len({r["tree"] for r in group})<need for group,need in ((train_rows,6),(cal,2),(test,2))):
        raise ValueError("Not enough measured independent trees to train and estimate the frozen comparison")
    out.mkdir(exist_ok=False,parents=True)
    estimates={}
    fit_metrics={}
    for learner in LEARNERS:
        networks,center,scale=train(train_rows,learner)
        frozen={"center":center,"scale":scale}
        for j,net in enumerate(networks):
            frozen.update({f"{j}_{k}":v.detach().numpy() for k,v in net.state_dict().items()})
        params=out/(learner+".npz")
        with params.open("xb") as stream:
            np.savez_compressed(stream,**frozen)
        y=labels(cal)
        weight=tree_weights(cal)
        trials=[]
        raw=predict(networks,center,scale,cal,learner,1.)
        for t in TEMPERATURES:
            p=predict(networks,center,scale,cal,learner,t)
            objective=float(weight@((y-p)**2).mean(1))
            trials.append((objective,t))
        loss,best=min(trials)
        p=predict(networks,center,scale,test,learner,best)
        fit_metrics[learner]=dict(temperature=best,calibration_brier=loss,raw_calibration_brier=float(
            weight@((y-raw)**2).mean(1)),test_brier=float(tree_weights(test)@((labels(test)-p)**2).mean(1)),file=str(params))
        estimates[learner]=p
        signed |= fingerprints([params])
    columns=("stop","stay","retreat","scores_only","scores_rgbd","observed_oracle")
    traces=[]
    for i,row in enumerate(test):
        plans=[row["options"][a]["planned_s"] for a in CHOICES]
        probabilities={k:v[i].tolist() for k,v in estimates.items()}
        compared={k:result(row,k if k in ("stop",*CHOICES) else decision(probabilities[k],plans)) for k in columns[:-1]}
        compared["observed_oracle"]=max([result(row,k) for k in ("stop",*CHOICES)],key=lambda r:r["utility"])
        traces.append(dict(tree=row["tree"],site=row["site"],context=row["context"],initial=row["first"],
                           uncertain=row["uncertain"],planned_s=plans,probabilities=probabilities,results=compared))
    allsets={"all_paired":list(range(len(test))),"original_uncertain":[i for i,r in enumerate(test) if r["uncertain"]]}
    scores={k:{col:stats([test[i] for i in ids],[traces[i]["results"][col] for i in ids]) for col in columns}
            for k,ids in allsets.items()}
    save(out/"fitted.json",dict(inputs=signed,modeling=fit_metrics,original_margin=data["native_model"]["min_margin"],
         fold_sizes={p:dict(used_trees=sorted({r["tree"] for r in part}),cases=len(part)) for p,part in
                    (("train",train_rows),("calibration",cal),("test",test))},
         policies=scores,test=traces,seconds_cost=SECONDS_COST,scope="Offline contextual-bandit decisions on actually "
         "observed paired interventions. The view choice is not an authorized grasp action. No field or closed-loop claim."))
    print(json.dumps(dict(test_policies=scores,head_metrics=fit_metrics)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","fit"))
    for k in ("root","scores","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    a=p.parse_args()
    if a.action=="freeze":
        freeze(a.root)
    elif a.scores and a.output:
        fit(a.root,a.scores,a.output)
    else:
        p.error("Fit only after acquiring and scoring the frozen cohort")
