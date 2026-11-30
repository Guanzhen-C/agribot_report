"""Matched image-only check for whether crop resolution helps distinguish a pre-grip view."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from .build_wrist_aperture_views import SCHEMA,SIZE
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save


SEED = 54521
VARIANTS = ("full","low_crop","high_crop")


class WristOptics(nn.Module):
    def __init__(self):
        super().__init__()
        sequence = []
        for cin,cout,window in ((3,16,5),(16,24,3),(24,32,3),(32,40,3)):
            sequence.extend((nn.Conv2d(cin,cout,window,stride=2,padding=window//2,bias=False),
                             nn.GroupNorm(4,cout),nn.SiLU()))
        self.image = nn.Sequential(*sequence,nn.AdaptiveAvgPool2d((3,3)),nn.Flatten())
        self.feature = nn.Sequential(nn.Linear(360,40),nn.LayerNorm(40),nn.SiLU())
        self.readiness = nn.Linear(40,1)

    def forward(self,x):
        return self.readiness(self.feature(self.image(x))).squeeze(-1)


def measures(scores,y,tree,cut):
    result,correct = {},[]
    for key in sorted(set(tree)):
        used = tree==key
        pos,neg = scores[used&(y==1)],scores[used&(y==0)]
        if not len(pos) or not len(neg):
            continue
        compare = pos[:,None]-neg[None,:]
        row = dict(tp=int((pos>=cut).sum()),tn=int((neg<cut).sum()),positives=len(pos),negatives=len(neg),
                   pair_order=float((np.sum(compare>0)+.5*np.sum(compare==0))/compare.size))
        row["balanced_accuracy"] = float(.5*(row["tp"]/len(pos)+row["tn"]/len(neg)))
        correct.append(row)
        result[int(key)] = row
    if not correct:
        raise ValueError("Need both real open and ready views in each held population")
    return dict(tree_mean_balanced_accuracy=float(np.mean([r["balanced_accuracy"] for r in correct])),
                tree_mean_pair_order=float(np.mean([r["pair_order"] for r in correct])),by_tree=result)


def threshold(score,y,trees):
    unique = np.unique(score)
    cuts = np.r_[unique[0]-.01,(unique[1:]+unique[:-1])*.5,unique[-1]+.01]
    return max((float(k) for k in cuts),key=lambda c:(measures(score,y,trees,c)["tree_mean_balanced_accuracy"],-abs(c)))


def study(a):
    raw = read(a.dataset)
    if raw["schema"]!=SCHEMA or tuple(raw["variants"])!=VARIANTS:
        raise ValueError("The three matched optical policies must compare the exact same original exposures")
    pins = raw["inputs"]|fingerprints([a.dataset,Path(__file__)])
    require_hashes(pins)
    with np.load(raw["arrays"],allow_pickle=False) as f:
        views,truth = f["images"],f["labels"]
    if views.shape!=(len(truth),3,3,SIZE,SIZE) or views.dtype!=np.uint8 or not np.isin(truth,[0,1]).all():
        raise ValueError("Expected matched raw optical data and binary physical-pair labels")
    role,tree = (np.asarray([r[k] for r in raw["rows"]]) for k in ("role","tree"))
    ids = {k:np.flatnonzero(role==k) for k in ("train","validation","test")}
    used = {k:set(tree[v]) for k,v in ids.items()}
    if sum(map(len,used.values()))!=len(set.union(*used.values())) or len(used["test"])<3:
        raise ValueError("A withheld tree cannot enter the optical training or threshold selection")
    choose = []
    for sign in (0,1):
        library = defaultdict(list)
        for i in ids["train"][truth[ids["train"]]==sign]:
            library[int(tree[i])].append(i)
        choose.append(library)
    a.output.mkdir(parents=True,exist_ok=False)
    result = {}
    for channel,branch in enumerate(VARIANTS):
        torch.manual_seed(SEED)
        generator = np.random.default_rng(SEED)
        model = WristOptics().to(a.device)
        optim = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.002)

        @torch.inference_mode()
        def rank(kind):
            model.eval()
            ix = ids[kind]
            return np.concatenate([model(torch.from_numpy(views[j,channel]).to(a.device).float()/127.5-1.).cpu().numpy()
                                  for j in np.array_split(ix,(len(ix)+23)//24)])

        best,model_state = (-1.,-1.),None
        for step in range(1,a.steps+1):
            model.train()
            ix=[]
            for bank in choose:
                keys=sorted(bank)
                for k in generator.choice(keys,10,replace=True):
                    ix.append(generator.choice(bank[k]))
            ix=np.asarray(ix,dtype=int)
            part = torch.from_numpy(views[ix,channel]).to(a.device).float()/255.
            for i,k in enumerate(generator.random(len(ix))<.5):
                if k:
                    part[i]=part[i].flip(dims=(-1,))
            gain = torch.empty((len(ix),1,1,1),device=a.device).uniform_(.82,1.18)
            axis = torch.empty((len(ix),3,1,1),device=a.device).uniform_(.92,1.08)
            pred = model((part*gain*axis).clamp(0.,1.)*2.-1.)
            y = torch.from_numpy(truth[ix]).to(a.device).float()
            loss = F.binary_cross_entropy_with_logits(pred,y)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),4.,error_if_nonfinite=True)
            optim.step()
            if step%20==0 or step==a.steps:
                i=ids["validation"]
                val=rank("validation")
                cut=threshold(val,truth[i],tree[i])
                measure=measures(val,truth[i],tree[i],cut)
                metric=measure["tree_mean_balanced_accuracy"],measure["tree_mean_pair_order"]
                if metric>best:
                    best=(metric[0],metric[1])
                    model_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                    selected,level=step,cut
                print(json.dumps(dict(variant=branch,step=step,validation_balanced_accuracy=metric[0],
                                      validation_pair_order=metric[1])),flush=True)
        model.load_state_dict(model_state)
        i=ids["test"]
        inference=rank("test")
        checkpoint=a.output/(branch+".safetensors")
        save_file(model_state,checkpoint,metadata=dict(schema=SCHEMA,variant=branch))
        result[branch] = dict(checkpoint=str(checkpoint),selected_step=selected,threshold=level,
            validation_balanced_accuracy=best[0],validation_pair_order=best[1],
            test=measures(inference,truth[i],tree[i],level),predictions=[dict(row=int(k),logit=float(x)) for k,x in zip(i,inference,strict=True)])
        pins |= fingerprints([checkpoint])
    require_hashes(pins)
    save(a.output/"comparison.json",dict(results=result,inputs=pins,scope="Offline optical evidence, not an arm policy or harvest."))
    print(json.dumps({k:v["test"] for k,v in result.items()}),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--steps",type=int,default=180)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    if a.steps<=0:
        p.error("Need a positive matched schedule")
    torch.set_num_threads(2)
    study(a)
