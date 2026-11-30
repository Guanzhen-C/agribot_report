"""Learn the same action's visibility change across matched occlusion interventions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .approach_capture import fingerprints,require_hashes
from .joint_stations import read,save
from .stem_axis_benchmark import load_models,maps
from .stem_transport_data import FULL_M,input_only,progress,rgbd
from .stem_transport_fit import sensed
from .terminal_view_forecast import GEOMETRY_SIZE,SEEDS,cloud,describe,output_scores,policies
from .terminal_view_online import load


PAIR_WEIGHT=.80
EPOCHS=180
PCTILE_SEED=2026112133


def describe_record(r,encoder,cutoff):
    camera=r["frames"]["0"]
    early,mid=[rgbd(Path(camera[phase]["path"])) for phase in ("early","middle")]
    feats=[input_only(early,FULL_M),input_only(mid,FULL_M-progress(early,mid))]
    anchors=[sensed(frame|dict(prob=p),cutoff) for frame,p in zip(feats,maps(encoder,"depth_mask",feats,"cpu"),strict=True)]
    contexts=[(f,cloud(f["depth"])) for f in (early,mid)]
    group=r["selected"]
    body=group["station"]["base"]
    cases=[]
    for action in group["actions"]:
        c=r["frames"][str(action["index"])]["labels"]
        cost=action["approach_duration_s"]
        x,h=describe(contexts,anchors,action["poses"]["terminal"]["tcp"],body,action["angle"],cost)
        cases.append(dict(index=action["index"],angle=action["angle"],duration_s=cost,features=x.tolist(),
                         projected_hint=h,points=c["paired_points"],observed=c["verified"]))
    return dict(tree=r["tree"],group=r["group"],site=r["site"],intervention=r["intervention"]["profile"],
                input_rgbd=[camera[phase]["path"] for phase in ("early","middle")],
                targeted=r["intervention"]["target_index"],count_axes=sum(a is not None for a in anchors),cases=cases)


def pairs(rows):
    index=defaultdict(list)
    descriptors=[]
    for r in rows:
        a=len(descriptors)
        descriptors.extend(r["cases"])
        index[r["tree"]].append((r,a))
    vals=[]
    for same in index.values():
        (x,a),(y,b)=same
        if (x["site"]!=y["site"] or x["intervention"]==y["intervention"] or
                [c["angle"] for c in x["cases"]]!=[c["angle"] for c in y["cases"]]):
            raise ValueError("A twin pair must alter observations, not the fruit or legal actions")
        vals.extend((a+i,b+i) for i in range(len(x["cases"])))
    return descriptors,np.array(vals,dtype=np.int64)


def fit(rows,n,seed,paired):
    samples,pair=pairs(rows)
    torch.manual_seed(seed)
    raw=np.asarray([x["features"][:n] for x in samples],np.float32)
    center=raw.mean(axis=0)
    scale=np.maximum(.06,raw.std(axis=0))
    XX=torch.from_numpy(np.clip((raw-center)/scale,-5.,5.))
    YY=torch.tensor(np.log1p([x["points"] for x in samples])/6.5,dtype=torch.float32)
    model=nn.Sequential(nn.Linear(n,16),nn.Tanh(),nn.Linear(16,1))
    opt=torch.optim.AdamW(model.parameters(),lr=.012,weight_decay=.03)
    w=torch.tensor(np.concatenate([np.full(len(r["cases"]),1./len(r["cases"])) for r in rows]),dtype=torch.float32)
    w/=w.mean()
    idx=0; each=[]
    for r in rows:
        count=len(r["cases"])
        each.append(slice(idx,idx+count))
        idx+=count
    for _ in range(EPOCHS):
        pred=model(XX)[:,0]
        within=torch.stack([F.smooth_l1_loss(pred[e,None]-pred[None,e],YY[e,None]-YY[None,e],beta=.17) for e in each]).mean()
        loss=(w*(pred-YY).square()).mean()+.5*within
        if paired:
            delta=pred[pair[:,0]]-pred[pair[:,1]]
            real=YY[pair[:,0]]-YY[pair[:,1]]
            loss+=PAIR_WEIGHT*F.smooth_l1_loss(delta,real,beta=.17)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval(),center,scale


def result(rows,methods):
    output=[]
    for r in rows:
        cases=r["cases"]
        forecast=policies(cases,methods)
        output.append({k:v for k,v in r.items() if k!="cases"}|dict(counts=[c["points"] for c in cases],
              mixed=0<sum(c["observed"] for c in cases)<len(cases),
              score={k:dict(chosen=i,visible=cases[i]["observed"],points=cases[i]["points"]) for k,i in forecast.items()}))
    return output


def summarize(scores):
    if not scores:
        return {}
    return {k:dict(profiles=len(scores),visible=sum(r["score"][k]["visible"] for r in scores),
            mean_points=float(np.mean([r["score"][k]["points"] for r in scores]))) for k in scores[0]["score"]}


def contrast(scores,first,second):
    each=defaultdict(list)
    for r in scores:
        a,b=(r["score"][k] for k in (first,second))
        each[r["tree"]].append((int(a["visible"])-int(b["visible"]),a["points"]-b["points"]))
    t=np.array([np.mean(each[k],axis=0) for k in sorted(each)])
    rng=np.random.default_rng(PCTILE_SEED)
    res=t[rng.integers(len(t),size=(2000,len(t)))].mean(axis=1)
    return dict(n_trees=len(t),mean=t.mean(axis=0).tolist(),bootstrap_95=np.percentile(res,(2.5,97.5),axis=0).tolist())


def run(captures,stem_fit,prior_fit,out):
    torch.set_num_threads(2)
    data,s,prior=[read(f) for f in (captures,stem_fit,prior_fit)]
    require_hashes(data["inputs"]|s["plan"]|prior["weights"])
    base=s["heads"][s["selected"]]
    encoder=load_models(base,"cpu")
    options={k:v for k,v in prior["weights"].items() if "/learned_projected_" in k}
    fixed,n=load(options)
    rows=[describe_record(r,encoder,base["cutoff"]) for r in data["records"]]
    train,test=([r for r in rows if r["group"]==fold] for fold in ("train","test"))
    if {r["tree"] for r in train}&{r["tree"] for r in test} or not train or not test:
        raise ValueError("The perturbation benchmark is grouped by whole tree before optics")
    out.mkdir(parents=True,exist_ok=False)
    models=[("v32_frozen",n,fixed)]
    paths=[]
    for name,width,use_pair in (("pose_only",GEOMETRY_SIZE,False),("vision_plain",n,False),("vision_paired",n,True)):
        trained=[fit(train,width,seed,use_pair) for seed in SEEDS]
        for seed,(net,mu,scale) in zip(SEEDS,trained,strict=True):
            p=out/f"{name}_{seed}.npz"
            np.savez_compressed(p,center=mu,scale=scale,**{k:v.numpy() for k,v in net.state_dict().items()})
            paths.append(p)
        models.append((name,width,trained))
    scores=result(test,models)
    results=dict(all=summarize(scores),by_target={g:summarize([r for r in scores if r["intervention"]==g])
              for g in ("higher_pitch","lower_pitch")},mixed=summarize([r for r in scores if r["mixed"]]))
    by_tree={m:contrast(scores,"vision_paired",m) for m in ("pitch","projected","vision_plain","v32_frozen")}
    save(out/"features.json",dict(inputs=fingerprints([captures,stem_fit,Path(__file__)])|base["weights"],rows=rows))
    save(out/"scores.json",dict(inputs=fingerprints([captures,stem_fit,prior_fit,out/"features.json",Path(__file__),*paths]),
         results=results,paired_tree_differences=by_tree,raw_profiles=scores,all_enrolled=data["registered"],
         training_samples=sum(len(r["cases"]) for r in train),training_trees=sorted({r["tree"] for r in train}),
         test_trees=sorted({r["tree"] for r in test}),
         scope="Simulated optical occlusion stress only; no manipulated scene in full-task native comparison. "
               "Six-way features use common early frames, never future observations or optical-mask geometry."))
    print(json.dumps(dict(result=results["all"],by_tree=by_tree)),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("captures","stem-fit","prior-fit","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    a=p.parse_args()
    run(a.captures,a.stem_fit,a.prior_fit,a.output)


if __name__=="__main__":
    main()
