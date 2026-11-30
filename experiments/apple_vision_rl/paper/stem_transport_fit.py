"""Train and assess metric stem persistence with tree-disjoint calibration."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .stem_axis import AxisMask, displacement, fit_visible, soft_intercept
from .stem_axis_benchmark import load_models, maps
from .stem_transport import frame_transform, line_at, persistent, visible_axis
from .stem_transport_data import live_paths, prior_examples


HERE = Path(__file__).resolve().parent
MODES = ("frame_depth","temporal_depth")
CUTOFFS = (.3,.45,.6,.75,.9)
SEEDS = (539,751,953)
STEPS = 175


def batches(paths):
    output, pairs = [], []
    for row in paths:
        indices = []
        for phase in ("early","middle"):
            if phase in row["frames"]:
                indices.append(len(output))
                output.append(row["frames"][phase]|dict(tree=row["tree"]))
        if len(indices)==2:
            pairs.append(indices)
    return output,pairs


def solve(rows,pairs,mode,seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = AxisMask()
    opt = torch.optim.AdamW(net.parameters(),lr=.0017,weight_decay=.01)
    x = torch.from_numpy(np.stack([r["x"] for r in rows]))
    x[:,6:] = 0.
    y = torch.from_numpy(np.stack([r["mask"] for r in rows])).float()
    offsets = torch.tensor([r["truth_m"]*1000. for r in rows],dtype=torch.float32)
    aligned = []
    for first,second in pairs:
        a,b = rows[first],rows[second]
        pose = frame_transform(b["xyz"],b["tcp"],b["base"],a["tcp"],a["base"])
        target = x[second].numpy().copy()
        target[:2] = np.stack(((pose[...,0]+.010)/.035,pose[...,1]/.025))
        aligned.append(target)
    aligned = torch.from_numpy(np.stack(aligned))
    pairs = np.asarray(pairs)
    counts = Counter(r["tree"] for r in rows)
    weight = np.array([1./counts[r["tree"]] for r in rows])
    weight /= weight.sum()
    tail = []
    for step in range(STEPS):
        ref = rng.choice(len(pairs),2)
        rand = rng.choice(len(x),4,p=weight)
        idx = np.r_[rand,pairs[ref].ravel()]
        imgs,mask = x[idx],y[idx]
        roi = imgs[:,5]
        logits = net(imgs)[:,0]
        prob = torch.sigmoid(logits)
        scale = roi*(1.+3.*mask)
        bce = F.binary_cross_entropy_with_logits(logits,mask,reduction="none")
        dice = 1.-(2.*(prob*mask).sum((1,2))+1.)/((prob*roi+mask).sum((1,2))+1.)
        p = soft_intercept(prob,imgs)
        adequate = mask.sum((1,2))>=24
        loss = (scale*bce).sum()/scale.sum().clamp_min(1.)+.55*dice.mean()
        if bool(adequate.any()):
            loss += .16*F.smooth_l1_loss(p[adequate]/3.,offsets[idx][adequate]/3.)
        if mode=="temporal_depth":
            # Two real views of one unchanged stem, scored in the first measured shell.
            follower = soft_intercept(prob[5::2],aligned[ref])
            loss += .28*F.smooth_l1_loss(follower/3.,p[4::2]/3.)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if step>=STEPS-12:
            tail.append(float(loss.detach()))
    return net.eval(),float(np.mean(tail))


def with_maps(paths,net,terminal_net,terminal_cutoff):
    pre = [(row,k) for row in paths for k in ("early","middle") if k in row["frames"]]
    last = [row for row in paths if "terminal" in row["frames"]]
    views = {}
    for (row,k),prob in zip(pre,maps(net,"depth_mask",[r["frames"][k] for r,k in pre],"cpu"),strict=True):
        views.setdefault(row["key"],{})[k] = row["frames"][k]|dict(prob=prob)
    for row,prob in zip(last,maps(terminal_net,"depth_mask",[r["frames"]["terminal"] for r in last],"cpu"),strict=True):
        views.setdefault(row["key"],{})["terminal"] = row["frames"]["terminal"]|dict(prob=prob,cutoff=terminal_cutoff)
    return views


def sensed(frame,cutoff):
    if frame is None:
        return None
    result = visible_axis(frame["prob"],frame["xyz"],frame["roi"],cutoff)
    return result|{k:frame[k] for k in ("tcp","base","stamp","path")} if result is not None else None


def estimate(views,cutoff,mode):
    last = views["terminal"]
    if mode=="none":
        return dict(valid=False,reason="baseline with no correction")
    if mode=="terminal":
        return fit_visible(last["prob"],last["xyz"],last["roi"],last["cutoff"])
    first = sensed(views.get("early"),cutoff)
    if mode=="untransported":
        return (dict(valid=True,offset_m=float(line_at(first["axis"],0.)[1])) if first is not None
                else dict(valid=False,reason="No early estimate"))
    if mode=="early_only":
        return persistent([first],last,consensus=False,fragment=False)
    if mode=="early_verified":
        return persistent([first],last,consensus=False,fragment=True)
    middle = sensed(views.get("middle"),cutoff)
    return persistent([first,middle],last,consensus=True,fragment=mode=="persistent")


def score(paths, views, cutoff, mode):
    trace = []
    for row in paths:
        v = views.get(row["key"],{})
        if "terminal" not in v:
            continue
        try:
            prediction = estimate(v,cutoff,mode)
        except ValueError as ex:
            prediction = dict(valid=False,reason=str(ex))
        shift = displacement(prediction)
        truth = v["terminal"]["truth_m"]
        residual = abs(truth-shift)
        trace.append(dict(key=row["key"],tree=row["tree"],angle_deg=row["angle_deg"],offset_mm=truth*1000.,
                          proposal_mm=shift*1000.,residual_mm=residual*1000.,eligible=prediction["valid"],
                          harmful=residual-abs(truth)>.00075,estimate=prediction,
                          paths={name:fr["path"] for name,fr in v.items()}))
    by_tree = Counter(t["tree"] for t in trace)
    error = sum(t["residual_mm"]/by_tree[t["tree"]] for t in trace)/len(by_tree) if by_tree else None
    return dict(n=len(trace),trees=len(by_tree),accepted=sum(t["eligible"] for t in trace),
                acted=sum(t["proposal_mm"]!=0. for t in trace),harmed=sum(t["harmful"] for t in trace),
                tree_residual_mm=error,raw_residual_mm=float(np.mean([t["residual_mm"] for t in trace])) if trace else None,
                correct=sum(t["proposal_mm"]*t["offset_mm"]>0 and abs(t["offset_mm"])>=1.5 for t in trace),
                needed=sum(abs(t["offset_mm"])>=1.5 for t in trace),trace=trace)


def get_terminal(old):
    config = read(old)["models"]["depth_mask"]
    return load_models(config,"cpu"),config["cutoff"]


def specification(data, prior, approach, late, extra):
    immutable = [data/"protocol.json",prior/"protocol.json",approach/"corpus_audit.json",late,
                 Path(__file__),HERE/"stem_transport.py",HERE/"stem_transport_data.py",HERE/"stem_axis.py"]
    if extra is not None:
        immutable.append(extra/"protocol.json")
    return dict(schema="learned-persistent-orchard-stem-v1",inputs=fingerprints(immutable),seeds=list(SEEDS),
                modes=list(MODES),cutoffs=list(CUTOFFS),steps=STEPS,
                policy="Calibrate the complete two-view agreement and terminal fragment gate without any test data.")


def train(data, prior, approach, late, plan, out, extra):
    train_,count,files = live_paths(data,"train")
    cal,cal_count,used = live_paths(data,"calibration")
    files.update(used)
    added_count = None
    if extra is not None:
        additional,added_count,added_inputs = live_paths(extra,"calibration")
        if {r["tree"] for r in additional}-set(read(data/"protocol.json")["groups"]["calibration"]):
            raise ValueError("Independent restarts must use calibration trees only")
        cal += additional
        files.update(added_inputs)
    rows,pairs = batches(train_)
    old,archived = prior_examples(prior,approach,set(read(data/"protocol.json")["groups"]["train"]))
    files.update(archived)
    if len(pairs)<4 or not any("terminal" in r["frames"] for r in cal) or len({r["tree"] for r in rows})<3:
        raise ValueError("Insufficient retained measured pairs for this comparison")
    rows += old
    late_net,late_cutoff = get_terminal(late)
    out.mkdir(parents=True,exist_ok=False)
    results = {}
    for mode in MODES:
        head,weights = [],[]
        for seed in SEEDS:
            net,loss = solve(rows,pairs,mode,seed)
            weight = out/f"{mode}_{seed}.npz"
            with weight.open("xb") as stream:
                np.savez_compressed(stream,**{k:v.detach().numpy() for k,v in net.state_dict().items()})
            head.append(net)
            weights.append(weight)
        candidate = with_maps(cal,head,late_net,late_cutoff)
        choice = []
        for cut in CUTOFFS:
            result = score(cal,candidate,cut,"persistent")
            objective = result["tree_residual_mm"]+.8*result["harmed"]/result["n"]
            choice.append((objective,-cut,result))
        objective,negative,final = min(choice,key=lambda row:row[:2])
        results[mode] = dict(weights=fingerprints(weights),cutoff=-negative,calibration=final,objective=objective)
        print(json.dumps(dict(mode=mode,cutoff=-negative,calibration={k:v for k,v in final.items() if k!="trace"})),flush=True)
    selected = min(MODES,key=lambda mode:results[mode]["objective"])
    out_ = dict(plan=fingerprints([plan]),sources=files,train=count,calibration=cal_count,
                calibration_restarts=added_count,new_frames=len(rows)-len(old),
                earlier_frames=len(old),training_pairs=len(pairs),heads=results,selected=selected,late=str(late))
    save(out/"fit.json",out_)


def evaluate(data, late, plan, fit, out):
    built = read(fit)
    require_hashes(built["plan"]|built["sources"])
    if built["late"]!=str(late) or str(plan) not in built["plan"]:
        raise ValueError("Use the original calibrated model for the sealed analysis")
    rows,counts,sources = live_paths(data,"test")
    late_net,late_cutoff = get_terminal(late)
    results = {}
    for mode,conf in built["heads"].items():
        cut = conf["cutoff"]
        views = with_maps(rows,load_models(conf,"cpu"),late_net,late_cutoff)
        results[mode] = {kind:score(rows,views,cut,kind) for kind in
                         ("none","terminal","untransported","early_only","early_verified","dual","persistent")}
    if out.exists():
        raise FileExistsError(out)
    save(out,dict(test=counts,results=results,selected=built["selected"],sources=sources|fingerprints([plan,fit]),
                  scope="Frozen sensor-only motion proposals, evaluated against measured terminal labels without execution."))
    for mode,reports in results.items():
        print(mode,json.dumps({k:{i:v for i,v in m.items() if i!="trace"} for k,m in reports.items()}),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","train","score"))
    for name in ("data","prior","approach","late","plan"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--fit",type=Path)
    p.add_argument("--extra-calibration",type=Path)
    a = p.parse_args()
    data,prior,approach,late,plan = (getattr(a,k).resolve() for k in ("data","prior","approach","late","plan"))
    extra = a.extra_calibration.resolve() if a.extra_calibration else None
    prespec = specification(data,prior,approach,late,extra)
    if a.mode=="freeze" and not plan.exists():
        save(plan,prespec)
        return
    if a.mode=="freeze" or not a.out or read(plan)!=prespec:
        p.error("Provide the unchanged registered analysis and a fresh output path")
    torch.set_num_threads(2)
    if a.mode=="train":
        train(data,prior,approach,late,plan,a.out.resolve(),extra)
    elif a.fit:
        evaluate(data,late,plan,a.fit.resolve(),a.out.resolve())
    else:
        p.error("The score phase requires --fit")


if __name__=="__main__":
    main()
