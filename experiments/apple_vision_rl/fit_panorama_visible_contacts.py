"""Test whether the actual panorama identifies contact direction without scene coordinates."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
import torch

from .build_panorama_visible_contacts import SCHEMA
from .continuous_dataset import sha256
from .continuous_rgb_grounding import RGBGrounding,rgb_colour_logits
from .fit_continuous_rgb_grounding import pixels_at
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save


class PanoramaRGB(RGBGrounding):
    def __init__(self):
        super().__init__()
        self.canvas.fill_(True)


def fit(a):
    raw = a.data/"dataset.json"
    manifest = read(raw)
    if manifest["schema"]!=SCHEMA:
        raise ValueError("The annotations must be actual panoramic contact evidence")
    require_hashes(manifest["inputs"])
    with np.load(a.data/"frames.npz",allow_pickle=False) as archive:
        x,y = archive["rgb"],archive["position"]
    role,trees = (np.asarray([r[field] for r in manifest["rows"]]) for field in ("role","tree"))
    ids = {phase:np.flatnonzero(role==phase) for phase in ("train","validation","test")}
    for phase,min_trees in (("train",7),("validation",2),("test",3)):
        if len(set(trees[ids[phase]]))<min_trees:
            raise ValueError("Keep the genuinely independent observation split")
        if set(trees[ids[phase]]) & set(trees[role!=phase]):
            raise ValueError("Disjoint whole orchard trees are required")
    fixed = np.median(y[ids["train"]],axis=0)
    values,counts = np.unique(trees[ids["train"]],return_counts=True)
    p = np.asarray([1./dict(zip(values,counts,strict=True))[t] for t in trees[ids["train"]]])
    rng = np.random.default_rng(47523)
    torch.set_num_threads(2)
    torch.manual_seed(47523)
    model = PanoramaRGB().to(a.device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0009,weight_decay=.0004)
    a.output.mkdir(parents=True,exist_ok=False)

    @torch.no_grad()
    def assess(phase):
        i = ids[phase]
        model.eval()
        image = torch.from_numpy(x[i]).to(a.device).float()/127.5-1.
        cameras = torch.ones(len(i),device=a.device,dtype=torch.int64)
        pred = pixels_at(model.map(image,cameras)).cpu().numpy()
        red = pixels_at(rgb_colour_logits(image,model.canvas)).cpu().numpy()
        expected = y[i]
        actual_error = np.linalg.norm(pred-expected,axis=1)
        swap = np.linalg.norm(expected[:,None]-expected[None,:],axis=-1)
        swap[trees[i,None]==trees[i][None]] = -1.
        swapped = swap.argmax(axis=1)
        eligible = swap[np.arange(len(i)),swapped]>32.
        med = lambda err:float(np.median([np.median(err[trees[i]==t]) for t in set(trees[i])]))
        return dict(n=len(i),trees=len(set(trees[i])),rgb_px=med(actual_error),
            fixed_px=med(np.linalg.norm(expected-fixed,axis=1)),colour_px=med(np.linalg.norm(expected-red,axis=1)),
            eligible_swaps=int(eligible.sum()),swap_wins=int((eligible & (actual_error < np.linalg.norm(pred[swapped]-expected,axis=1))).sum()),
            by_case=[dict(site=manifest["rows"][j]["site"],label=q.tolist(),predicted=r.tolist(),error_px=float(d))
                     for j,q,r,d in zip(i,expected,pred,actual_error,strict=True)])

    best,selected,params = float("inf"),0,None
    for step in range(1,a.steps+1):
        model.train()
        i = rng.choice(ids["train"],size=12,p=p/p.sum())
        image = torch.from_numpy(x[i]).to(a.device).float()/255.
        target = torch.from_numpy(y[i]).to(a.device)
        flip = torch.rand(len(i),device=a.device)<.5
        image[flip] = image[flip].flip(-1)
        target[flip,0] = 255.-target[flip,0]
        gain = torch.empty((len(i),1,1,1),device=a.device).uniform_(.83,1.17)
        loss = model.loss((image*gain).clamp(0.,1.)*2.-1.,torch.ones(len(i),device=a.device,dtype=torch.int64),target)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Grounding fit produced a nonfinite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step%40==0 or step==a.steps:
            m = assess("validation")["rgb_px"]
            if m<best:
                best,selected,params = m,step,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            print(json.dumps(dict(step=step,validation_tree_median_px=m,loss=float(loss.detach()))),flush=True)
    model.load_state_dict(params)
    test = assess("test")
    admissible = (test["rgb_px"]<.85*test["fixed_px"] and test["rgb_px"]<1.05*test["colour_px"]
                  and test["eligible_swaps"]>=3 and 2*test["swap_wins"]>test["eligible_swaps"])
    output = a.output/"panorama_contact_feature.safetensors"
    save_file(params,output,metadata={"schema":SCHEMA})
    pins = manifest["inputs"]|fingerprints([raw,Path(__file__)])
    require_hashes(pins)
    result = dict(checkpoint=str(output),sha256=sha256(output),selected=selected,admitted=bool(admissible),
                  validation=assess("validation"),test=test,inputs=pins,
                  scope="Independent-tree image-only diagnostic; not an approach result or successful pick.")
    save(a.output/"results.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("inputs",)}),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--steps",type=int,default=440)
    a = p.parse_args()
    if a.steps<40:
        p.error("Require repeated validation during the optical fit")
    fit(a)
