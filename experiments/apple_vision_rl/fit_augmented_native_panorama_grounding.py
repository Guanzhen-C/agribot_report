"""Recalibrate the deployed panoramic feature with independent original-tree anchors."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file,save_file
import torch

from . import fit_panorama_visible_contacts as old
from .build_verified_wrist_panorama_grounding import SCHEMA as ADDITION
from .continuous_joint_observation import TCP_AND_JOINTS
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save


def measure(model, images, marks, trees, ids):
    with torch.inference_mode():
        model.eval()
        image = torch.from_numpy(images[ids]).float()/127.5-1.
        cam = torch.ones(len(ids),dtype=torch.int64)
        xy = old.pixels_at(model.map(image,cam)).numpy()
    error = np.linalg.norm(xy-marks[ids],axis=1)
    per_tree = {int(t):float(np.median(error[trees[ids]==t])) for t in sorted(set(trees[ids]))}
    return dict(tree_median_px=float(np.median(list(per_tree.values()))),per_tree_px=per_tree,frames=len(ids))


def choose(rng,indices,trees,n):
    groups = {t:indices[trees[indices]==t] for t in set(trees[indices])}
    return [rng.choice(groups[rng.choice(sorted(groups))]) for _ in range(n)]


def run(a):
    prior,new = map(read,(a.original/"dataset.json",a.addition))
    if prior["schema"] != old.SCHEMA or new["schema"] != ADDITION:
        raise ValueError("Use only independently sampled and physically witnessed visual supervision")
    start = read(a.fit)["results"][TCP_AND_JOINTS]
    pins = fingerprints([a.original/"dataset.json",a.addition,a.fit,Path(__file__)])
    source = prior["inputs"],new["inputs"]
    if any(source[0][k]!=source[1][k] for k in source[0].keys()&source[1].keys()):
        raise ValueError("The mounted panorama evidence cannot come from different scene versions")
    pins |= source[0]|source[1]|{start["weights"]:start["weights_sha256"]}
    require_hashes(pins)
    with np.load(a.original/"frames.npz",allow_pickle=False) as f:
        x0,y0 = f["rgb"],f["position"]
    with np.load(new["arrays"],allow_pickle=False) as f:
        use = np.flatnonzero(f["supported"][:,0])
        x1,y1 = f["images"][use,1],f["panorama_wrist_pixel"][use,0]
    trees0 = np.array([r["tree"] for r in prior["rows"]])
    trees = np.r_[trees0,[new["rows"][i]["tree"] for i in use]]
    role = np.array([r["role"] for r in prior["rows"]])
    train = np.flatnonzero(role=="train")
    validation,test = (np.flatnonzero(role==r) for r in ("validation","test"))
    additional = np.arange(len(x0),len(x0)+len(x1))
    if (len(set(trees[validation]))<2 or len(set(trees[test]))<3 or len(set(trees[additional]))<2 or
            set(trees[np.r_[train,additional]])&set(trees[np.r_[validation,test]])):
        raise ValueError("Freeze validation/test trees before adding the new view frames")
    x,y = np.concatenate((x0,x1)),np.concatenate((y0,y1))
    actor = load_file(start["weights"],device="cpu")
    model = old.PanoramaRGB()
    tower = "panorama."
    model.load_state_dict({k.removeprefix(tower):v for k,v in actor.items() if k.startswith(tower)},strict=True)
    del actor
    old_validation,old_test = (measure(model,x,y,trees,phase) for phase in (validation,test))
    fitting = torch.optim.AdamW(model.parameters(),lr=2.2e-4,weight_decay=.001)
    rng = np.random.default_rng(67904)
    torch.manual_seed(67905)
    snapshot,best,step_best = None,float("inf"),0
    for i in range(1,a.steps+1):
        ids = choose(rng,train,trees,7)+choose(rng,additional,trees,5)
        image = torch.from_numpy(x[ids]).float()/255.
        target = torch.from_numpy(y[ids].copy()).float()
        flip = torch.rand(len(ids))<.5
        image[flip] = image[flip].flip(-1)
        target[flip,0] = 255.-target[flip,0]
        gain = torch.empty((len(ids),1,1,1)).uniform_(.89,1.11)
        model.train()
        loss = model.loss((image*gain).clamp(0.,1.)*2.-1.,torch.ones(len(ids),dtype=torch.long),target)
        if not bool(torch.isfinite(loss)):
            raise ValueError("Training divergence cannot certify a visual feature")
        fitting.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),3.)
        fitting.step()
        if i%30==0 or i==a.steps:
            median = measure(model,x,y,trees,validation)["tree_median_px"]
            if median<best:
                snapshot = {k:v.detach().clone() for k,v in model.state_dict().items()}
                best,step_best = median,i
            print(json.dumps(dict(step=i,loss=float(loss.detach()),validation_tree_median_px=median)),flush=True)
    model.load_state_dict(snapshot)
    new_validation,new_test = (measure(model,x,y,trees,phase) for phase in (validation,test))
    improved = (new_test["tree_median_px"] <= .85*old_test["tree_median_px"] and
                new_validation["tree_median_px"] <= old_validation["tree_median_px"] and all(
                new_test["per_tree_px"][t] <= old_test["per_tree_px"][t]+7 for t in old_test["per_tree_px"]))
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    model_file = a.output/"supplemented_panorama.safetensors"
    save_file(snapshot,str(model_file),metadata={"schema":old.SCHEMA})
    summary = dict(admitted=improved,selected_step=step_best,training_frames=len(train)+len(additional),
        before_validation=old_validation,after_validation=new_validation,before_test=old_test,after_test=new_test)
    save(a.output/"results.json",dict(summary|dict(inputs=pins|fingerprints([model_file]),checkpoint=str(model_file),
         scope="Image-only calibration. No measured contact position, action, or safety predicate at inference changed.")))
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("original","addition","fit","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--steps",type=int,default=300)
    a = p.parse_args()
    if a.steps<30:
        p.error("Require enough updates for an independent validation checkpoint")
    torch.set_num_threads(2)
    run(a)
