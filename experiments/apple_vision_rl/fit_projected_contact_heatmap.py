"""Assess whether actual RGB can recover a proprioceptively measured contact mark."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
import torch

from .build_projected_contact_views import SCHEMA
from .continuous_dataset import sha256
from .continuous_rgb_grounding import RGBGrounding, rgb_colour_logits
from .fit_continuous_rgb_grounding import pixels_at, prepare
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


SEED = 43283
VIEWS = ("wrist","overview")


def summarize(errors, trees):
    per_tree = [np.median(errors[trees==group]) for group in sorted(set(trees))]
    return dict(tree_median_px=float(np.median(per_tree)),mean_px=float(np.mean(errors)),
                within_12_px=int(np.count_nonzero(errors<=12.)))


def fit(a):
    root = a.dataset.parent
    manifest, archive = read(a.dataset), root/"frames.npz"
    if manifest["schema"] != SCHEMA or str(archive) not in manifest["inputs"]:
        raise ValueError("Need contact marks derived from actual hand feedback")
    require_hashes(manifest["inputs"])
    with np.load(archive,allow_pickle=False) as compressed:
        x,y,roles,trees,eyes,_ = prepare(compressed)
    run = {(role,eye):np.flatnonzero((roles==role)&(eyes==eye))
           for role in ("train","validation","test") for eye in range(2)}
    eligible = [eye for eye in range(2) if len(run["train",eye])>=12
                and len(set(trees[run["validation",eye]]))>=2]
    if not eligible:
        raise ValueError("Not enough independent validation images to run a meaningful proof")
    a.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = RGBGrounding().to(a.device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0004)
    med = [np.median(y[run["train",eye]],axis=0) if eye in eligible else None for eye in range(2)]
    samples = {}
    for eye in eligible:
        ids = run["train",eye]
        groups, frequency = np.unique(trees[ids],return_counts=True)
        p = np.array([1./dict(zip(groups,frequency,strict=True))[t] for t in trees[ids]])
        samples[eye] = (ids,p/p.sum())
    pins = manifest["inputs"] | fingerprints([a.dataset,Path(__file__),Path(RGBGrounding.map.__code__.co_filename)])
    save(a.output/"protocol.json",dict(inputs=pins,eligible=[VIEWS[k] for k in eligible],seed=SEED,steps=a.steps,
        scope="Conditional 2D experiment only. No inference control integration or harvest result."))

    @torch.inference_mode()
    def eval_role(role):
        model.eval()
        output = {}
        for eye in eligible:
            ids = run[role,eye]
            if not len(ids):
                continue
            pred, colour = [], []
            for part in np.array_split(ids, max(1,(len(ids)+15)//16)):
                image = torch.from_numpy(x[part]).to(a.device).float()/127.5-1.
                camera = torch.full((len(image),),eye,device=a.device)
                pred.append(pixels_at(model.map(image,camera)).cpu().numpy())
                colour.append(pixels_at(rgb_colour_logits(image,model.canvas)).cpu().numpy())
            anchor = np.concatenate(pred)
            shift = np.linalg.norm(y[ids,None]-y[ids][None],axis=2)
            shift[trees[ids,None]==trees[ids][None]] = -1.
            partner = shift.argmax(axis=1)
            masked = shift[np.arange(len(ids)),partner]>=25.
            error = np.linalg.norm(anchor-y[ids],axis=1)
            output[VIEWS[eye]] = dict(n=len(ids),trees=len(set(trees[ids])),rgb=summarize(error,trees[ids]),
                fixed=summarize(np.linalg.norm(med[eye]-y[ids],axis=1),trees[ids]),
                colour=summarize(np.linalg.norm(np.concatenate(colour)-y[ids],axis=1),trees[ids]),
                different_tree_swaps=int(masked.sum()),rgb_assignment_wins=int(
                    np.sum(masked & (error < np.linalg.norm(anchor[partner]-y[ids],axis=1)))))
        return output

    best, selected, state = float("inf"), 0, None
    for step in range(1,a.steps+1):
        model.train()
        ids = np.concatenate([rng.choice(ix,8,replace=True,p=p) for ix,p in samples.values()])
        batch = torch.from_numpy(x[ids]).to(a.device).float()/255.
        target = torch.from_numpy(y[ids]).to(a.device)
        flip = torch.rand(len(ids),device=a.device) < .5
        batch[flip] = batch[flip].flip(-1)
        target[flip,0] = 255.-target[flip,0]
        gain = torch.empty((len(ids),1,1,1),device=a.device).uniform_(.86,1.13)
        loss = model.loss((batch*gain).clamp(0.,1.)*2.-1.,torch.from_numpy(eyes[ids]).to(a.device),target)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Nonfinite measured heatmap objective")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        optimizer.step()
        if step%50==0 or step==a.steps:
            valid = eval_role("validation")
            score = np.mean([row["rgb"]["tree_median_px"] for row in valid.values()])
            print(json.dumps(dict(step=step,loss=float(loss.detach()),validation_tree_median_px=float(score))),flush=True)
            if score < best:
                best, selected = score,step
                state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state)
    checkpoint = (a.output/"contact_heatmap.safetensors").resolve()
    save_file(state,checkpoint,metadata={"schema":SCHEMA})
    valid,test = eval_role("validation"),eval_role("test")
    admitted = all(r["trees"]>=4 and r["rgb"]["tree_median_px"] < r["fixed"]["tree_median_px"]
                   and r["different_tree_swaps"]>=8
                   and 2*r["rgb_assignment_wins"]>r["different_tree_swaps"] for r in test.values())
    admitted &= len(test)==len(eligible)
    result = dict(checkpoint=str(checkpoint),checkpoint_sha256=sha256(checkpoint),selected_step=selected,validation=valid,
        test=test,admitted_for_action_study=bool(admitted),
        scope="Only 2D measured contact localizability; not a complete VLA policy.")
    require_hashes(pins)
    save(a.output/"results.json",result)
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--steps",type=int,default=600)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args = p.parse_args()
    if args.steps < 50:
        p.error("At least 50 measured gradient updates are required")
    fit(args)
