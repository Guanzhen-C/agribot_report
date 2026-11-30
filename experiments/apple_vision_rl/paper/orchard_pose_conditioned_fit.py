"""Train and evaluate a deadline-priced contextual policy over checked wrist views."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_pose_conditioned_capture import MENU, SCHEMA
from .orchard_pose_conditioned_evidence import FOLDS, VERIFIED
from .orchard_pregrasp_fit import SECONDS_COST, first_features, stats, tree_weights


FIT = "measured-pose-factorized-view-selection-v1"
INPUTS = ("scores_only","scores_rgb","scores_rgbd")
TEMPS = (.65,1.,1.45,2.3)
SEEDS = (49,149,249)
STEPS = 140
LAMBDA = .35
MIN_TRAIN_TREES = 6
MIN_TRAIN_DISCORDANT = 3
MIN_TEST_TREES = 2
DESCRIPTORS = (
    (0.,0.,0.), (1.,0.,0.), (1.,-1.,0.), (1.,1.,0.), (1.,-1.,-1.), (1.,1.,1.),
)


def freeze(root):
    lock = root/"protocol.json"
    cfg = read(lock)
    if (cfg["schema"],tuple(cfg["menu"]))!=(SCHEMA,MENU):
        raise ValueError("Learning registration needs the locked acquisition roster")
    require_hashes(cfg["inputs"])
    p = Path(__file__).resolve()
    files = [lock,p,p.with_name("orchard_pose_conditioned_evidence.py"),p.with_name("orchard_pregrasp_fit.py")]
    save(root/"learning_protocol.json",dict(schema=FIT,inputs=fingerprints(files),menu=MENU,inputs_modes=INPUTS,
        folds={f:sorted(j["tree"] for j in cfg["jobs"] if j["fold"]==f) for f in FOLDS},
        descriptors=DESCRIPTORS,temperature_grid=TEMPS,seeds=SEEDS,steps=STEPS,seconds_cost=SECONDS_COST,
        pair_weight=LAMBDA,min_train_trees=MIN_TRAIN_TREES,min_train_discordant=MIN_TRAIN_DISCORDANT,
        min_test_trees=MIN_TEST_TREES,training="Masked tree-weighted BCE and within-frame ranking of discordant legal labels.",
        selection="Positive expected legal vote pair minus reserved-time cost; otherwise abstain.",
        test="Only complete six-action intersections; report availability and non-trigger counts separately."))


def inputs(row, mode):
    if mode=="scores_rgb":
        full = first_features(row,"scores_rgbd")
        n = len(row["first"]["scores"])+1
        return np.r_[full[:n],full[n+18:]]
    return first_features(row,mode)


def observed(rows):
    m = np.array([[a in r["outcomes"] for a in MENU] for r in rows],dtype=bool)
    y = np.array([[r["outcomes"].get(a,False) for a in MENU] for r in rows],dtype=np.float32)
    return y.reshape(-1,len(MENU)),m.reshape(-1,len(MENU))


def fit_networks(rows,mode):
    import torch
    from torch import nn
    from torch.nn import functional as F

    matrix = np.stack([inputs(r,mode) for r in rows])
    weight = tree_weights(rows)
    center = np.average(matrix,axis=0,weights=weight)
    scale = np.maximum(np.sqrt(np.average((matrix-center)**2,axis=0,weights=weight)),.1)
    x = torch.from_numpy(np.clip((matrix-center)/scale,-5.,5.))
    descriptors = torch.tensor(DESCRIPTORS)
    y,m = map(torch.from_numpy,observed(rows))
    w = torch.from_numpy(weight)
    pair = (y[:,:,None]>y[:,None,:]) & m[:,:,None] & m[:,None,:]
    norm = pair.sum((1,2)).clamp_min(1)
    heads = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        encoder = nn.Sequential(nn.Linear(x.shape[1],12),nn.Tanh())
        value = nn.Sequential(nn.Linear(15,8),nn.Tanh(),nn.Linear(8,1))
        fit = torch.optim.AdamW([*encoder.parameters(),*value.parameters()],lr=.012,weight_decay=.03)
        for _ in range(STEPS):
            z = scores(encoder,value,x,descriptors)
            bce = F.binary_cross_entropy_with_logits(z,y,reduction="none")
            ranking = F.softplus(-(z[:,:,None]-z[:,None,:]))
            loss = w@((bce*m).sum(1)/m.sum(1)+LAMBDA*(ranking*pair).sum((1,2))/norm)
            fit.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*encoder.parameters(),*value.parameters()],1.)
            fit.step()
        heads.append((encoder.eval(),value.eval()))
    return heads,center,scale


def scores(encoder,value,x,actions):
    import torch

    h = encoder(x)[:,None,:].expand(-1,len(MENU),-1)
    a = actions[None,:,:].expand(len(x),-1,-1)
    return value(torch.cat((h,a),axis=-1)).squeeze(-1)


def forecast(params,rows,mode,t):
    import torch

    heads,center,scale = params
    x = torch.from_numpy(np.clip((np.stack([inputs(r,mode) for r in rows])-center)/scale,-5.,5.))
    d = torch.tensor(DESCRIPTORS)
    with torch.no_grad():
        return np.mean([torch.sigmoid(scores(encoder,value,x,d)/t).numpy() for encoder,value in heads],0)


def choice(p,cost):
    probabilities,timing = (np.asarray(v,dtype=float) for v in (p,cost))
    if any(v.shape!=(len(MENU),) or not np.isfinite(v).all() or np.any(v<0) for v in (probabilities,timing)) or (
            np.any(probabilities>1.)):
        raise ValueError("A view policy needs finite probabilities and separately preplanned time costs")
    utility = probabilities-SECONDS_COST*timing
    i = int(np.argmax(utility))
    return MENU[i] if utility[i]>0 else "stop"


def result(row, action):
    if action=="stop":
        return dict(action=action,legal=False,time_s=0.,utility=0.)
    o = row["options"][action]
    yes,sec = o["accepted"],o["seconds"]
    return dict(action=action,legal=yes,time_s=sec,utility=float(yes)-SECONDS_COST*sec)


def opportunity(rows):
    active = [r for r in rows if r["trigger"]]
    support = [r for r in active if r["outcomes"]]
    full = [r for r in support if len(r["outcomes"])==len(MENU)]
    return dict(exposed=len(rows),triggered=len(active),supported=len(support),complete=len(full),
                supported_trees=sorted({r["tree"] for r in support}),
                complete_trees=sorted({r["tree"] for r in full}),
                discordant_trees=sorted({r["tree"] for r in support if set(r["outcomes"].values())=={True,False}}),
                choices={a:dict(available=sum(a in r["outcomes"] for r in support),
                                legal=sum(bool(r["outcomes"].get(a)) for r in support)) for a in MENU})


def study(root, evidence, out):
    import torch

    torch.set_num_threads(2)
    registration = root/"learning_protocol.json"
    lock,data = read(registration),read(evidence)
    signed = lock["inputs"]|data["inputs"]|fingerprints([registration,evidence])
    require_hashes(signed)
    splits = {f:sorted(j["tree"] for j in data["jobs"] if j["fold"]==f) for f in FOLDS}
    if (lock["schema"],data["schema"],lock["folds"],data["config"])!=(FIT,VERIFIED,splits,str(root/"protocol.json")):
        raise ValueError("Audited trials are not the pre-registered acquisition")
    if any(r["tree"] not in splits[r["fold"]] for r in data["rows"]):
        raise ValueError("The same fruit context cannot span two folds")
    output = dict(schema=FIT,support={f:opportunity([r for r in data["rows"] if r["fold"]==f])
                                    for f in FOLDS},fits={},policies={},test=[],
                  scope="Offline paired single-view choice; no conclusion about live selection latency or task success.")
    q = output["support"]
    out.mkdir(parents=True,exist_ok=False)
    if (len(q["train"]["supported_trees"])<MIN_TRAIN_TREES or
            len(q["train"]["discordant_trees"])<MIN_TRAIN_DISCORDANT):
        output["status"] = "insufficient_independent_training_contrasts"
    else:
        output["status"] = "trained_pending_complete_holdout"
        train = [r for r in data["rows"] if r["fold"]=="train" and r["trigger"] and r["outcomes"]]
        complete = {f:[r for r in data["rows"] if r["fold"]==f and len(r["outcomes"])==len(MENU)] for f in FOLDS[1:]}
        prob = {}
        for mode in INPUTS:
            nets = fit_networks(train,mode)
            heads,center,scale = nets
            weights = dict(center=center,scale=scale,actions=np.asarray(DESCRIPTORS))
            for i,(trunk,head) in enumerate(heads):
                for group,layer in (("trunk",trunk),("head",head)):
                    weights.update({f"{i}_{group}_{k}":v.detach().numpy() for k,v in layer.state_dict().items()})
            file = out/(mode+".npz")
            with file.open("xb") as fp:
                np.savez_compressed(fp,**weights)
            signed |= fingerprints([file])
            cal = complete["calibration"]
            t, brier = 1.,None
            if len(q["calibration"]["complete_trees"])>=2:
                target,_ = observed(cal)
                w = tree_weights(cal)
                brier,t = min((float(w@((forecast(nets,cal,mode,g)-target)**2).mean(1)),g) for g in TEMPS)
            output["fits"][mode] = dict(weights=str(file),temperature=t,calibration_brier=brier)
            if len(q["test"]["complete_trees"])>=MIN_TEST_TREES:
                prob[mode] = forecast(nets,complete["test"],mode,t)
        if prob:
            output["status"] = "paired_offline_evaluation"
            y,measured = observed(train)
            w = tree_weights(train)[:,None]
            prior = ((y*measured*w).sum(0)+.05)/((measured*w).sum(0)+.1)
            fixed = ("stop",*MENU)
            test = complete["test"]
            for i,row in enumerate(test):
                costs = [row["options"][a]["planned_s"] for a in MENU]
                forecasts = {mode:p[i].tolist() for mode,p in prob.items()}
                policies = {k:result(row,k) for k in fixed} | {
                           k:result(row,choice(p,costs)) for k,p in forecasts.items()}
                policies["training_rates"] = result(row,choice(prior,costs))
                policies["oracle"] = max((policies[a] for a in fixed),key=lambda r:r["utility"])
                output["test"].append(dict(tree=row["tree"],record=row["record"],costs=costs,forecasts=forecasts,
                                           outcomes=row["outcomes"],policies=policies))
            for policy in output["test"][0]["policies"]:
                output["policies"][policy] = stats(test,[r["policies"][policy] for r in output["test"]])
            y,_ = observed(test)
            for mode in prob:
                output["fits"][mode]["test_brier"] = float(tree_weights(test)@((prob[mode]-y)**2).mean(1))
    save(out/"evaluation.json",output|dict(inputs=signed))
    print(json.dumps({k:output[k] for k in ("status","support","fits","policies")}),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","fit"))
    for k in ("root","evidence","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    a = p.parse_args()
    if a.action=="freeze":
        freeze(a.root)
    elif a.evidence and a.output:
        study(a.root,a.evidence,a.output)
    else:
        p.error("Fit only on audited native trials")
