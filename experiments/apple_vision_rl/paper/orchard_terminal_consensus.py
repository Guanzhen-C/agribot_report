"""Learn to verify raw stem depth with two independently observed prior axes."""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch import nn
from torch.nn import functional as F

from parked_scene import TCP
from .adaptive_stem_views import MIN_PAIR_M
from .approach_capture import fingerprints, require_hashes
from .joint_stations import digest, read, save
from .stem_axis_benchmark import load_models, maps
from .stem_match_plan import pose_gap
from .stem_transport import MAX_CHANGE_M, corroborate, frame_transform, line_at, transport
from .stem_transport_data import FULL_M, input_only, progress, rgbd
from .stem_transport_fit import get_terminal, sensed
from .terminal_view_labels import labels


SCHEMA = "paired-stem-mask-geometric-consensus-v1"
SEED = 2026112136
SEEDS = (67,167,267)
CUTOFFS = (.10,.20,.30,.40,.50,.60,.70,.80,.90,.95)
STEPS = 90
PIXELS = 176
NAMES = ("rgbd_retrained","two_view_conditioned")


@dataclass
class Picture:
    tree: int
    case: dict
    early: list
    features: np.ndarray
    raw: dict
    truth: np.ndarray
    old: np.ndarray
    old_cutoff: float
    axes: tuple | None
    truth_available: bool
    eligible: np.ndarray


def two_axes(anchors, raw, *, live):
    if len(anchors)!=2 or any(a is None for a in anchors) or pose_gap(anchors[0]["tcp"],anchors[1]["tcp"])[0]<MIN_PAIR_M:
        return None
    result = []
    try:
        for a in anchors:
            if live:
                result.append(transport(a,raw))
            else:
                # The archived static renders have no continuous clock across worlds.
                shift = pose_gap(a["base"],raw["base"])
                distance = pose_gap(a["tcp"],raw["tcp"])[0]
                if shift[0]>.008 or shift[1]>.035 or not .013<=distance<=.112:
                    return None
                result.append(frame_transform(a["axis"],a["tcp"],a["base"],raw["tcp"],raw["base"]))
        intercepts = [line_at(a,0.) for a in result]
        if (any(abs(p[1])>.014 or abs(p[2]-TCP[2])>.020 for p in intercepts) or
                abs(intercepts[0][1]-intercepts[1][1])>MAX_CHANGE_M or
                abs(intercepts[0][2]-intercepts[1][2])>.004 or
                abs(line_at(result[0],-.010)[1]-line_at(result[1],-.010)[1])>MAX_CHANGE_M):
            return None
        mean = np.mean([np.stack((line_at(a,-.010),line_at(a,.005))) for a in result],axis=0)
    except ValueError:
        return None
    return (*result,mean)


def distances(xyz,axis):
    a,b = np.asarray(axis,dtype=float)
    unit = (b-a)/np.linalg.norm(b-a)
    diff = xyz-a
    squared = np.square(diff).sum(axis=-1)-np.square(diff@unit)
    return np.sqrt(np.maximum(squared,0.))


def inputs(raw, old, axes):
    # Fixed physical scaling; account for the same local shape and old-head score in each learned control.
    channels = raw["x"].transpose(1,2,0)
    depth = raw["xyz"][...,2]
    smooth = gaussian_filter(depth,.8)
    gx,gy = np.gradient(smooth)
    edge = np.hypot(gx,gy)
    local = np.stack([old,edge.clip(0,.009)/.009,(depth-smooth).clip(-.007,.007)/.007],axis=-1)
    x = np.concatenate([channels,local],axis=-1).astype(np.float32)
    if axes:
        d = np.stack([distances(raw["xyz"],a) for a in axes],axis=-1).clip(0.,.015)/.015
        x = np.concatenate([x,d],axis=-1).astype(np.float32)
    return x


def load_corpus(source, fit):
    s = read(source)
    model = read(fit)
    require_hashes(s["inputs"]|model["plan"])
    protocol = source.with_name("protocol.json")
    if str(protocol) not in s["inputs"]:
        raise ValueError("The paired images lack the signed source registration")
    cat = Path(read(protocol)["catalogue"])
    catalogue = read(cat)
    require_hashes(catalogue["fingerprints"])
    by_site = {x["site"]:x for x in catalogue["sites"]}
    early = model["heads"][model["selected"]]
    encoder = load_models(early,"cpu")
    terminal,cutoff = get_terminal(Path(model["late"]))
    data = []
    for r in s["records"]:
        f = r["frames"]["0"]
        initial,mid = [rgbd(Path(f[p]["path"])) for p in ("early","middle")]
        rows = [input_only(initial,FULL_M),input_only(mid,FULL_M-progress(initial,mid))]
        priors = [sensed(row|dict(prob=p),early["cutoff"]) for row,p in zip(
            rows,maps(encoder,"depth_mask",rows,"cpu"),strict=True)]
        items = list(r["frames"].items())
        ending = [input_only(rgbd(Path(v["terminal"]["path"])),None) for _,v in items]
        for (i,e),latest,p in zip(items,ending,maps(terminal,"depth_mask",ending,"cpu"),strict=True):
            with (np.load(e["terminal"]["path"],allow_pickle=False) as original,
                  np.load(e["without_stem"]["path"],allow_pickle=False) as hidden):
                lab,truth = labels(original,hidden,by_site[r["site"]])
            if lab!=e["labels"]:
                raise ValueError("Frozen paired stem rays must reproduce exactly")
            axes = two_axes(priors,latest,live=False)
            patch = latest["roi"]&(latest["xyz"][...,0]>=-.026)&(latest["xyz"][...,0]<=-.008)
            data.append(Picture(r["tree"],dict(site=r["site"],profile=r["intervention"]["profile"],
                partition=r["group"],direction=int(i),file=e["terminal"]["path"]),priors,
                inputs(latest,p,axes),latest,truth,p,cutoff,axes,lab["verified"],patch))
    return data,s["inputs"]|model["plan"]|fingerprints([source,protocol,fit,cat,Path(__file__),Path(model["late"])])


def model_width(picture,name):
    return picture.features.shape[-1]-(3 if name=="rgbd_retrained" else 0)


def network(width):
    return nn.Sequential(nn.Linear(width,24),nn.SiLU(),nn.Linear(24,12),nn.SiLU(),nn.Linear(12,1))


def train(records, name, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    examples = [r for r in records if r.axes and np.any(r.eligible)]
    if not examples:
        raise ValueError("No usable training examples with real depth")
    width = model_width(examples[0],name)
    by_tree = Counter(r.tree for r in examples)
    data = []
    for r in examples:
        positive = r.features[r.eligible&r.truth,:width]
        negative = r.features[r.eligible&~r.truth,:width]
        active = min(PIXELS//2,len(positive))
        reject = min(PIXELS-active,len(negative))
        y = np.r_[np.ones(active),np.zeros(reject)]
        x = np.concatenate([positive[rng.choice(len(positive),active,replace=False)],
                            negative[rng.choice(len(negative),reject,replace=False)]],axis=0)
        data.append((x,y,np.full(len(y),1./(by_tree[r.tree]*len(y)))))
    x,y,w = (np.concatenate(part,axis=0).astype(np.float32) for part in zip(*data))
    xy = torch.from_numpy(x)
    expected = torch.from_numpy(y)
    importance = torch.from_numpy(w/w.mean())
    model = network(width)
    opt = torch.optim.AdamW(model.parameters(),lr=.007,weight_decay=.014)
    for _ in range(STEPS):
        idx = torch.from_numpy(rng.integers(len(x),size=min(1152,len(x))))
        score = model(xy[idx])[:,0]
        loss = (F.binary_cross_entropy_with_logits(score,expected[idx],reduction="none")*importance[idx]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval()


def scores(x, fits):
    with torch.inference_mode():
        ts = torch.from_numpy(x)
        return torch.stack([n(ts)[:,0].sigmoid() for n in fits]).mean(0).numpy()


def forecast(records, model_sets):
    result = []
    for r in records:
        variants = {"frozen_unconditioned":r.old}
        if r.axes:
            geom = distances(r.raw["xyz"],r.axes[-1])
            variants["projection_only"] = np.exp(-geom/.004)
            for name,fits in model_sets.items():
                out = np.zeros_like(r.old)
                out[r.eligible] = scores(r.features[r.eligible,:model_width(r,name)],fits)
                variants[name] = out
        result.append(variants)
    return result


def judge(records, stored, name, cutoff):
    result = []
    for r,s in zip(records,stored,strict=True):
        c = r.old_cutoff if name=="frozen_unconditioned" else cutoff
        p = s.get(name)
        if r.axes and p is not None:
            gate = corroborate(r.axes[-1],r.raw|dict(prob=p,cutoff=c))
            mask = r.eligible&(p>=c)
        else:
            gate = dict(verified=False,inliers=0,surface=0)
            mask = np.zeros_like(r.truth)
        result.append(r.case|dict(tree=r.tree,geometric_pair=r.axes is not None,verified_truth=r.truth_available,
                            passed=bool(gate["verified"]),true_px=int((mask&r.truth).sum()),
                            false_px=int((mask&~r.truth).sum()),**{k:v for k,v in gate.items() if k!="verified"}))
    return result


def summary(rows):
    return dict(cases=len(rows),trees=len({r["tree"] for r in rows}),supported=sum(r["verified_truth"] for r in rows),
                with_geometry=sum(r["geometric_pair"] for r in rows),
                accept_true=sum(r["passed"] and r["verified_truth"] for r in rows),
                accept_false=sum(r["passed"] and not r["verified_truth"] for r in rows),
                true_px=sum(r["true_px"] for r in rows),false_px=sum(r["false_px"] for r in rows))


def run(capture, stem_fit, output):
    torch.set_num_threads(2)
    rows, sources = load_corpus(capture,stem_fit)
    all_development = {r.tree for r in rows if r.case["partition"]=="train"}
    test = [r for r in rows if r.case["partition"]=="test"]
    validate = set(sorted(all_development,key=lambda t:digest(SEED,"cutoff-only",t))[:3])
    if len(all_development)<7 or len({r.tree for r in test})<5 or all_development&{r.tree for r in test}:
        raise ValueError("Need disjoint fitting, threshold and native-held-out tree groups")
    fitting = [r for r in rows if r.tree in all_development-validate]
    validation = [r for r in rows if r.tree in validate]
    output.mkdir(exist_ok=False,parents=True)
    model, ckpts = {}, []
    for kind in NAMES:
        model[kind] = [train(fitting,kind,i) for i in SEEDS]
        for seed,net in zip(SEEDS,model[kind],strict=True):
            file = output/f"{kind}_{seed}.npz"
            np.savez_compressed(file,**{k:v.detach().numpy() for k,v in net.state_dict().items()})
            ckpts.append(file)
    options, calibrated, details = {}, {}, {}
    curves = forecast(validation,model)
    selections = ("frozen_unconditioned","projection_only",*NAMES)
    for method in selections:
        results = [dict(cutoff=t,**summary(judge(validation,curves,method,t)))
                   for t in ((None,) if method=="frozen_unconditioned" else CUTOFFS)]
        options[method] = results
        calibrated[method] = min(results,key=lambda r:(r["accept_false"],-r["accept_true"],r["false_px"],
                                                        -r["true_px"],r["cutoff"] or 0.))["cutoff"]
    scores_ = forecast(test,model)
    for name,t in calibrated.items():
        details[name] = judge(test,scores_,name,t)
    result = {m:summary(v) for m,v in details.items()}
    save(output/"report.json",dict(schema=SCHEMA,inputs=sources|fingerprints(ckpts),checkpoints=fingerprints(ckpts),
        capture=str(capture),stem_fit=str(stem_fit),fit_trees=sorted(all_development-validate),threshold_trees=sorted(validate),
        test_trees=sorted({r.tree for r in test}),cutoffs=calibrated,development=options,test=result,details=details,
        scope="Native depth and counterfactual supervision from isolated static pose renders; no live or time-valid claim. "
              "Only independent measured early poses feed geometry and the original raw terminal depth remains required."))
    print(json.dumps(dict(test=result,cutoffs=calibrated),ensure_ascii=False),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("capture","fit","output"):
        p.add_argument("--"+arg,type=lambda s:Path(s).resolve(),required=True)
    a = p.parse_args()
    run(a.capture,a.fit,a.output)


if __name__=="__main__":
    main()
