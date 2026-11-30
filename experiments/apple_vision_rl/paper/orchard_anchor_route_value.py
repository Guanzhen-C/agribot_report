"""Fit a two-decision view policy using only measured anchor-route transitions."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_anchor_route_audit import OBSERVED, UNAVAILABLE, VERIFIED, stand_off
from .orchard_anchor_route_bank import MENU, SCHEMA as BANK
from .orchard_canonical_observability import read_camera, support
from .orchard_cylindrical_center import load_fit, mapped
from .orchard_depth_parallax_policy import foreground, predicted_block
from .orchard_stem_evidence_transport import measured_cloud
from .stem_transport_data import input_only, rgbd
from .stem_transport_fit import sensed
from .terminal_view_capture import compose


SCHEMA = "physically-sampled-anchor-fqi-v69"
PRICE = .055
SEEDS = (124, 751, 1609)
POLICIES = ("forward", "axial", "projection", "one_stage", "fitted_q", "oracle")


def lock(acquisition, output):
    q = read(acquisition)
    if q["schema"]!=BANK:
        raise ValueError("Use a locked physical alternative-view bank")
    inputs = q["inputs"]|fingerprints([acquisition,Path(__file__)])
    require_hashes(inputs)
    save(output,dict(schema=SCHEMA,inputs=inputs,acquisition=str(acquisition),groups=q["groups"],
         price=PRICE,seeds=SEEDS,action_count=len(MENU),
         scope="Plan availability, initial RGB-D and observed first view only. All target labels come after the action. "
               "No simulator or held-out appearance in inference. Development case replay, not a new driven rollout."))


def camera_state(path, terminal, body, optics):
    view = read_camera(Path(path))
    _,tcp,depth = view
    centre = np.asarray(compose(body,terminal))
    samples = foreground(depth,tcp,centre[:3])
    local = Rotation.from_quat(tcp[3:]).inv().apply(samples-centre[:3])
    stats = np.r_[np.median(local,axis=0),np.quantile(local[:,1],[.25,.75])] if len(local) else np.zeros(5)
    z = support(measured_cloud(view),centre[:3])
    current = rgbd(Path(path))
    d = stand_off(current,terminal,body)
    axis = None
    if .018<=d<=.087:
        net, cutoff, _ = optics
        row, = mapped([input_only(current,d)],net,cutoff)
        axis = sensed(row, cutoff)
    source = np.r_[np.log1p(len(samples)),np.clip(stats/.05,-4.,4.),np.log1p(z[:,:2].sum()),
                   float(axis is not None),np.log1p(axis["count"] if axis else 0)]
    # Only a nominal commanded-axis tube, never a rendered fruit pose.
    step = np.array([[x,y,0.] for x in np.linspace(-.022,.009,13) for y in (-.002,0.,.002)])
    query = centre[:3]+Rotation.from_quat(centre[3:]).apply(step)
    return source, samples, query, tcp, depth.shape, axis is not None


def context(row, optics):
    opts = row["options"]
    if not row["initial"] or any(x["status"] not in (OBSERVED,*UNAVAILABLE) for x in opts.values()):
        return row|dict(status="not_fully_observed",transitions={})
    if not any(o["status"]==OBSERVED for o in opts.values()):
        return row|dict(status="no_admissible_route",transitions={})
    start,fore,tube,tcp,shape,_ = camera_state(row["initial"],row["terminal"],row["base"],optics)
    values = Rotation.from_quat(tcp[3:])
    states = {}
    for name in MENU:
        o = opts[name]
        if o["status"]!=OBSERVED:
            continue
        c = [np.asarray(compose(row["base"],x)) for x in o["goal"][:2]]
        p = [predicted_block(fore,tube,g,shape) for g in c]
        delta = values.inv().apply(c[0][:3]-tcp[:3])
        rotation = (values.inv()*Rotation.from_quat(c[0][3:])).magnitude()
        x = np.r_[start,p,delta/.035,rotation/.15,o["plan_s"]/8.]
        first = o["frames"]["first"]
        after,_,_,_,_,visible = camera_state(first["path"],row["terminal"],row["base"],optics)
        raw = read(Path(o["source"]))
        seen_s = (max(first["matched_ns"])-raw["begin_ns"])*1e-9
        end = o["elapsed_s"]
        if not 0.<seen_s<end<=8. or not o["plan_s"]>0. or o["useful"] and not visible:
            raise RuntimeError("Incompatible physical state timestamps or terminal evidence")
        y = np.r_[x,after,seen_s/8.,(8.-seen_s)/8.]
        states[name] = dict(initial=x.tolist(),after_first=y.tolist(),projected_block=p,anchor_ready=visible,
                            planned_s=o["plan_s"],first_s=seen_s,elapsed_s=end,useful=o["useful"])
    return {k:row[k] for k in ("tree","site","split","profile","mechanism_pilot","initial")}|dict(
        status="available",transitions=states)


def complete_rows(rows):
    return [dict(o,tree=r["tree"],choice=k) for r in rows for k,o in r["transitions"].items()]


def fit(rows, field, target, seed):
    """Small, tree-balanced head; no resampling individual frames as independent data."""
    if not rows:
        raise ValueError("No measured transitions support fitting")
    x = np.asarray([r[field] for r in rows],np.float32)
    y = np.asarray(target,np.float32)
    per = Counter(r["tree"] for r in rows)
    w = torch.tensor([1./per[r["tree"]] for r in rows],dtype=torch.float32)
    mid = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0),.30)
    z = torch.from_numpy(((x-mid)/scale).clip(-5.,5.))
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[-1],12),nn.Tanh(),nn.Linear(12,1))
    opt = torch.optim.AdamW(net.parameters(),lr=.008,weight_decay=.08)
    for _ in range(175):
        opt.zero_grad(set_to_none=True)
        pred = net(z).flatten()
        error = nn.functional.smooth_l1_loss(pred,torch.from_numpy(y),beta=.20,reduction="none")
        loss = (error*w).sum()/w.sum()
        loss.backward()
        opt.step()
    return net.eval(),mid,scale


def infer(net, feats):
    n,mid,sd = net
    with torch.no_grad():
        x = np.asarray(feats,dtype=np.float32)
        return float(n(torch.from_numpy(((x-mid)/sd).clip(-5.,5.))).item())


def continuation(row):
    return float(row["useful"])-PRICE*(row["elapsed_s"]-row["first_s"]) if row["anchor_ready"] else 0.


def backward(rows,seed):
    used = [r for r in rows if r["anchor_ready"]]
    # Fit each continuation target out of tree before the stage-zero update.
    rank_trees = sorted({r["tree"] for r in used})
    if len(rank_trees)<3 or not {x["useful"] for x in used}=={False,True}:
        return None
    next_value = {}
    for tree in rank_trees:
        extra = [r for r in used if r["tree"]!=tree]
        f = fit(extra,"after_first",[continuation(r) for r in extra],seed)
        for r in (v for v in used if v["tree"]==tree):
            next_value[id(r)] = infer(f,r["after_first"])
    lab = [-PRICE*r["first_s"]+max(0.,min(1.,next_value.get(id(r),0.))) for r in rows]
    base = [continuation(r)-PRICE*r["first_s"] for r in rows]
    state = fit(rows,"initial",lab,seed)
    terminal = fit(used,"after_first",[continuation(r) for r in used],seed)
    simple = fit(rows,"initial",base,seed)
    return dict(fitted_q=state,continue_q=terminal,one_stage=simple)


def action(row, mode, heads):
    graph = row["transitions"]
    if not graph:
        return None,False
    if mode in ("forward","axial"):
        return (mode,graph[mode]["anchor_ready"]) if mode in graph else (None,False)
    if mode=="projection":
        scores = {k:1.-max(v["projected_block"])-PRICE*v["planned_s"] for k,v in graph.items()}
    elif mode=="oracle":
        scores = {k:max(continuation(r),0.)-PRICE*r["first_s"] for k,r in graph.items()}
    else:
        scores = {k:infer(heads[mode],v["initial"]) for k,v in graph.items()}
    name = max(scores,key=lambda k:(scores[k],-MENU.index(k)))
    if scores[name]<=0.:
        return None,False
    o = graph[name]
    cont = o["anchor_ready"]
    if mode=="fitted_q":
        cont = cont and infer(heads["continue_q"],o["after_first"])>0.
    if mode=="oracle":
        cont = cont and continuation(o)>0.
    return name,cont


def rollout(row, mode, heads=None):
    name,go = action(row,mode,heads)
    o = row["transitions"].get(name)
    spent = (o["elapsed_s"] if go else o["first_s"]) if o is not None else 0.
    result = bool(go and o["useful"])
    return dict(tree=row["tree"],profile=row["profile"],status=row["status"],choice=name,continued=go,
                time_s=spent,useful=result,utility=float(result)-PRICE*spent)


def metrics(rows,mode,heads=None):
    data = [rollout(r,mode,heads) for r in rows]
    eligible = [d for d in data if d["status"]=="available"]
    n = len(data)
    trees = {r["tree"] for r in eligible}
    per = {t:float(np.mean([x["utility"] for x in eligible if x["tree"]==t])) for t in sorted(trees)}
    return dict(locked=n,measured_contexts=len(eligible),useful=sum(x["useful"] for x in data),
                nonproductive_continuation=sum(x["continued"] and not x["useful"] for x in data),
                stopped_after_first=sum(x["choice"] is not None and not x["continued"] for x in data),
                average_measured_time_s=float(np.mean([d["time_s"] for d in eligible])) if eligible else None,
                tree_mean_utility=float(np.mean(list(per.values()))) if per else None,rows=data)


def learn(protocol, audit, optics_path, out):
    frozen, audited = map(read,(protocol,audit))
    if (frozen["schema"]!=SCHEMA or audited["schema"]!=VERIFIED or
            audited["groups"]!=frozen["groups"] or
            audited["inputs"].get(frozen["acquisition"])!=frozen["inputs"][frozen["acquisition"]] or
            audited["inputs"].get(str(optics_path))!=fingerprints([optics_path])[str(optics_path)]):
        raise ValueError("Acquisition, optical model or prespecified tree fold changed")
    signed = audited["inputs"]|frozen["inputs"]|fingerprints([protocol,audit,optics_path])
    require_hashes(signed)
    torch.set_num_threads(2)
    optics = load_fit(optics_path)
    contexts = [context(r,optics) for r in audited["rows"]]
    a,b,c = ([r for r in contexts if r["split"]==key] for key in ("train","calibration","test"))
    out.mkdir(exist_ok=False,parents=True)
    detail = out/"physical_transitions.json"
    save(detail,dict(inputs=signed,rows=contexts,tree_folds=audited["groups"]))
    signed |= fingerprints([detail])
    plain = {m:dict(calibration=metrics(b,m),test=metrics(c,m)) for m in ("forward","axial","projection","oracle")}
    weights = []
    for seed in SEEDS:
        nets = backward(complete_rows(a),seed)
        if nets is None:
            continue
        results = {}
        for mode, (net,mean,sd) in nets.items():
            dest = out/f"{mode}_{seed}.npz"
            np.savez_compressed(dest,mean=mean,sd=sd,**{k:v.detach().numpy() for k,v in net.state_dict().items()})
            signed |= fingerprints([dest])
            results[mode] = str(dest)
        weights.append(dict(seed=seed,weights=results,policies={m:dict(
                 calibration=metrics(b,m,nets),test=metrics(c,m,nets)) for m in ("one_stage","fitted_q")}))
    cov = {k:dict(coverage=Counter(r["status"] for r in rows),support_trees=sorted(
        {r["tree"] for r in rows if r["status"]=="available"}),
        differential=sum(len({v["useful"] for v in r["transitions"].values()})>1 for r in rows))
           for k,rows in (("train",a),("calibration",b),("test",c))}
    save(out/"scores.json",dict(schema=SCHEMA,inputs=signed,coverage=cov,controls=plain,trained=weights,
         scope="Physically matched camera-policy replay. Labels are accurate center inference, not a gripper "
               "action, contact or harvest. Paired strata without complete outcomes remain unavailable."))
    short = lambda d:{k:d["test"][k] for k in ("useful","nonproductive_continuation","tree_mean_utility")}
    print(json.dumps(dict(coverage=cov,controls={m:short(v) for m,v in plain.items()},
                    learned=[{m:short(v) for m,v in s["policies"].items()} for s in weights])),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","fit"))
    for v in ("acquisition","output","analysis","audit","optics"):
        p.add_argument("--"+v,required=v=="output",type=lambda s:Path(s).resolve())
    a = p.parse_args()
    if a.command=="freeze":
        lock(a.acquisition,a.output)
    else:
        learn(a.analysis,a.audit,a.optics,a.output)
