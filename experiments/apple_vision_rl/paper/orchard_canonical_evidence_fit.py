"""Fit a held-tree depth readout and a one-step, budgeted view policy."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_canonical_observability import NFEATURES, NRAW, NSELECT, PROBE_LIMIT_S, SCHEMA as DATA, VIEWS
from .orchard_depth_parallax_policy import MIN_POINTS, TIME_PRICE
from .orchard_evidence_cohort import SCHEMA as COHORT
from .orchard_oblique_views import CAMERA_RESERVE_S


SCHEMA = "tree_disjoint_canonical_visibility_and_view_policy_v1"
MODES = {"canonical":NFEATURES,"unregistered":NRAW,"x":NSELECT}
SEEDS = (51,151,251)
STEPS = 160
MIN_TREES = 5


def register(split,out):
    cohort = read(split)
    if cohort["schema"]!=COHORT:
        raise ValueError("Expected locked, disjoint tree partitions")
    files = [Path(__file__),Path(__file__).with_name("orchard_canonical_observability.py"),split]
    save(out,dict(schema=SCHEMA,split=str(split),partitions=cohort["partitions"],inputs=fingerprints(files),
         seeds=SEEDS,steps=STEPS,seconds_cost=TIME_PRICE,view_budget_s=PROBE_LIMIT_S,camera_reserve_s=CAMERA_RESERVE_S,
         planned_time="The original planned_s includes the full camera reserve once.",
         geometry_fallback_points=MIN_POINTS,
         calibration="Maximum observed recall at zero calibration false allowances. Abstain without both classes.",
         learning="Two-head tiny MLP estimating visibility and ray coverage. Separate one-step contextual value from "
                  "the initial depth, action and precomputed motion time, no post-motion observations.",
         evaluation="Context policies compared on complete planned-feasible measurements, with single-view audit, "
                    "native trigger and ray recovery reported separately; no feedback from evaluation to training."))


def rows(doc):
    for r in doc["rows"]:
        for name in VIEWS:
            if name in r["options"]:
                yield r["tree"], name, r["options"][name]


def arrays(doc,mode):
    a = list(rows(doc))
    d = np.asarray([q[mode] for _,_,q in a],dtype=np.float32)
    if d.shape!=(len(a),MODES[mode]) or not np.isfinite(d).all():
        raise ValueError(f"Malformed {mode} measurement matrix: {d.shape}")
    y = np.array([[float(x[2]["visible"]),x[2]["fraction"]] for x in a],dtype=np.float32)
    return d,y,[x[0] for x in a]


def fit(doc,mode):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(2)
    x,y,trees = arrays(doc,mode)
    count = Counter(trees)
    if len(count)<MIN_TREES or len(set(y[:,0]))!=2:
        raise ValueError("Too little tree or positive/negative support to train")
    w = np.asarray([1/count[t] for t in trees],dtype=np.float32)
    w /= w.sum()
    mean = np.average(x,axis=0,weights=w)
    scale = np.sqrt(np.average((x-mean)**2,axis=0,weights=w)).clip(.12,None)
    x = torch.from_numpy(np.clip((x-mean)/scale,-5.,5.))
    w,y = map(torch.from_numpy,(w,y))
    ensemble = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(MODES[mode],32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,2))
        optimizer = torch.optim.AdamW(net.parameters(),lr=.008,weight_decay=.03)
        for _ in range(STEPS):
            z = net(x)
            loss = .65*F.binary_cross_entropy_with_logits(z[:,0],y[:,0],reduction="none")
            loss += .35*(z[:,1].sigmoid()-y[:,1]).square()
            optimizer.zero_grad(set_to_none=True)
            (loss*w).sum().backward()
            optimizer.step()
        layers = [dict(w=layer.weight.detach().tolist(),b=layer.bias.detach().tolist()) for layer in net[::2]]
        ensemble.append(layers)
    return dict(mean=mean.tolist(),scale=scale.tolist(),ensemble=ensemble,mode=mode,train_trees=sorted(count),count=len(trees))


def prediction(model,x):
    x = np.asarray(x,dtype=float)
    n = np.clip((x-model["mean"])/model["scale"],-5.,5.)
    out = []
    for layers in model["ensemble"]:
        z = n
        for i,layer in enumerate(layers):
            z = z @ np.asarray(layer["w"],dtype=float).T + layer["b"]
            if i+1 != len(layers):
                z = np.tanh(z)
        out.append(1./(1.+np.exp(-np.clip(z,-35.,35.))))
    return np.mean(out,axis=0)


def scalar(q,kind):
    if kind!="line":
        raise ValueError(f"Unexpected readout {kind}")
    return (q["shared_inner_centre"]*17+q["shared_inner_bins"])/136.


def conservative(score,y):
    pos,neg = score[y],score[~y]
    if not len(pos) or not len(neg):
        return None
    good = pos[pos>neg.max()]
    # The strict nextafter also keeps bins tied with a negative from passing.
    return float(np.nextafter(neg.max(),np.inf)) if len(good) else None


def decision(score,threshold):
    return threshold is not None and score>=threshold


def counts(score,y,cutoff):
    allow = np.array([decision(s,cutoff) for s in score],dtype=bool)
    return dict(n=len(y),tp=int((allow&y).sum()),fp=int((allow&~y).sum()),
                fn=int((~allow&y).sum()),tn=int((~allow&~y).sum()))


def scores(models,source):
    qs = [r[2] for r in rows(source)]
    if not qs:
        return {m:np.empty(0) for m in ("canonical","unregistered","line","native")}
    return {"canonical":prediction(models["canonical"],[q["canonical"] for q in qs])[:,0],
            "unregistered":prediction(models["unregistered"],[q["unregistered"] for q in qs])[:,0],
            "line":np.array([scalar(q,"line") for q in qs]),"native":np.array([q["native"] for q in qs],float)}


def checked(path,fold,lock):
    doc = read(path)
    if (doc["schema"],doc["fold"],doc["split"])!=(DATA,fold,lock["split"]):
        raise ValueError("Use separated locked folds")
    actual = {r["tree"] for r in doc["rows"]}|{r["tree"] for r in doc["excluded"]}
    if actual!=set(lock["partitions"][fold]):
        raise ValueError(f"Tree enrollment mismatch for {fold}")
    require_hashes(doc["inputs"])
    return doc


def train(protocol,training,calibration,out):
    p = read(protocol)
    require_hashes(p["inputs"])
    a,b = checked(training,"train",p),checked(calibration,"calibration",p)
    models = {m:fit(a,m) for m in MODES}
    raw = scores(models,b)
    y = np.array([q["visible"] for _,_,q in rows(b)],dtype=bool)
    thresholds = {m:(.5 if m=="native" else conservative(z,y)) for m,z in raw.items()}
    cal = {m:counts(z,y,thresholds[m]) for m,z in raw.items()}
    save(out,dict(schema=SCHEMA,protocol=str(protocol),models=models,thresholds=thresholds,calibration=cal,
         sources=dict(training=str(training),calibration=str(calibration)),
         inputs=p["inputs"]|fingerprints([protocol,training,calibration]),
         scope="Optical support only. Exposes no close command or autonomous authorization."))
    print(json.dumps(dict(thresholds=thresholds,calibration=cal)),flush=True)


def utility(p,f,s):
    return .2*p+.8*f-TIME_PRICE*s


def forecast(model,options,available=None):
    q = {a:o for a,o in options.items() if a in VIEWS and
         o["planned_s"]<=PROBE_LIMIT_S and (available is None or a in available)}
    outputs = {}
    if not q:
        return outputs
    for a,p in zip(q,prediction(model,[o["x"] for o in q.values()]),strict=True):
        outputs[a] = float(utility(*p,q[a]["planned_s"]))
    return outputs


def summarize(policies):
    result = {}
    for name in {n for x in policies for n in x["predictions"]}:
        items = [r["predictions"][name] for r in policies]
        present = [x for x in items if x is not None]
        result[name] = dict(contexts=len(items),selected=len(present),
                            choices=Counter(x["view"] for x in present),
                            available=sum(x["visible"] for x in present),native=sum(x["native"] for x in present),
                            retained_after_gate=sum(x["allowed"] for x in present),
                            false_after_gate=sum(x["allowed"] and not x["visible"] for x in present),
                            recovered=sum(x["recovered"] for x in present),
                            supported_fraction=None if not present else float(np.mean([x["fraction"] for x in present])),
                            mean_checked_s=None if not present else float(np.mean([x["s"] for x in present])),
                            mean_utility=None if not present else float(np.mean([x["realized"] for x in present])))
    return result


def test(checkpoint,data,out):
    bundle = read(checkpoint)
    require_hashes(bundle["inputs"])
    protocol = read(Path(bundle["protocol"]))
    r = checked(data,"test",protocol)
    p = scores(bundle["models"],r)
    y = np.array([q["visible"] for _,_,q in rows(r)],dtype=bool)
    t = bundle["thresholds"]
    audit = {m:counts(z,y,t[m]) for m,z in p.items()}
    tree = np.array([k for k,_,_ in rows(r)])
    per_tree = {str(k):{m:counts(z[tree==k],y[tree==k],t[m]) for m,z in p.items()} for k in sorted(set(tree))}
    policies, excluded = [], []
    for context in r["rows"]:
        if context["profile"]=="clear":
            continue
        q = context["options"]
        if set(q)!=set(VIEWS):
            excluded.append(dict(tree=context["tree"],profile=context["profile"],views=sorted(q)))
            continue
        value = forecast(bundle["models"]["x"],q)
        realized = {a:float(utility(q[a]["visible"],q[a]["fraction"],q[a]["s"])) for a in value}

        def choose(scores):
            return max(scores,key=lambda a:(scores[a],-VIEWS.index(a)),default=None)

        def info(a):
            if a not in value:
                return None
            z = q[a]
            evidence = float(prediction(bundle["models"]["canonical"],z["canonical"])[0])
            return dict(view=a,visible=z["visible"],native=z["native"],fraction=z["fraction"],
                        recovered=z["hidden_recovered"],realized=realized[a],allowed=decision(evidence,t["canonical"]),s=z["s"])

        geometric = {a:1.-q[a]["projected"]-TIME_PRICE*q[a]["planned_s"] for a in value}
        depth = "retreat" if "retreat" in value and q["retreat"]["x"][0]<np.log1p(MIN_POINTS) else choose(geometric)
        actions = dict(fixed_stay="stay",fixed_retreat="retreat",depth_geometry=depth,
                       learned=choose(value),realized_upper_bound=choose(realized))
        policies.append(dict(tree=context["tree"],profile=context["profile"],trigger=context["trigger"],
                             hidden_rays=context["hidden_rays"],predictions={k:info(a) for k,a in actions.items()}))
    summary = summarize(policies)
    save(out,dict(schema=SCHEMA,inputs=bundle["inputs"]|r["inputs"]|fingerprints([checkpoint,data]),
         readout=audit,per_tree=per_tree,policies=policies,summary=summary,excluded=r["excluded"]+excluded,
         trigger_only=summarize([q for q in policies if q["trigger"]]),
         scope="Logged, measured physical camera choices on tree-held-out layouts. Optimization is contextual one-step "
               "offline learning, not a long-horizon RL or task-completion outcome."))
    print(json.dumps(dict(readout=audit,contexts=len(policies),summary=summary,excluded=r["excluded"]+excluded)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="cmd",required=True)
    for command,arguments in (("register",("split","output")),("train",("protocol","training","calibration","output")),
                              ("test",("checkpoint","data","output"))):
        f = s.add_parser(command)
        for k in arguments:
            f.add_argument("--"+k,required=True,type=lambda x:Path(x).resolve())
    a = p.parse_args()
    if a.cmd=="register":
        register(a.split,a.output)
    elif a.cmd=="train":
        train(a.protocol,a.training,a.calibration,a.output)
    else:
        test(a.checkpoint,a.data,a.output)
