"""Fit a position-free contact heatmap on signed original-orchard observations."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from . import fit_panorama_visible_contacts as stock
from .build_verified_wrist_panorama_grounding import SCHEMA as DUAL_VIEW
from .continuous_joint_observation import TCP_AND_JOINTS
from .continuous_rgb_grounding import CELL, GRID, rgb_colour_logits
from .fit_augmented_native_panorama_grounding import choose
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


SCHEMA = "original-orchard-local-contact-contrast-v1"


class LocalContactMap(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(3, 16, 5, padding=2), nn.SiLU(), nn.AvgPool2d(2),
            nn.Conv2d(16, 24, 3, padding=1), nn.SiLU(), nn.AvgPool2d(2),
            nn.Conv2d(24, 28, 3, padding=1), nn.SiLU(), nn.AvgPool2d(2),
            nn.Conv2d(28, 32, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv2d(32, 1, 1),
        )
        voxels = (torch.arange(GRID, dtype=torch.float32) + .5)*CELL
        y, x = torch.meshgrid(voxels, voxels, indexing="ij")
        self.register_buffer("grid", torch.stack((x, y)), persistent=False)

    def heat(self, image):
        if image.ndim != 4 or image.shape[1:] != (3, 256, 256):
            raise ValueError("Use actual 256x256 wide panorama RGB only")
        # The reprojection leaves missing rays black. Do not vote at missing rays.
        visible = F.max_pool2d((image.amax(dim=1, keepdim=True) > -.985).float(), 8).squeeze(1).bool()
        if not visible.flatten(1).any(1).all():
            raise ValueError("A panorama has no camera evidence")
        return self.local(image).squeeze(1).masked_fill(~visible, -1.e4)

    def objective(self, image, xy):
        logits = self.heat(image)
        distance = (self.grid[None]-xy[:,:,None,None]).square().sum(1)
        visible = logits > -1.e3
        close, far = visible & (distance <= 12**2), visible & (distance >= 24**2)
        if not (close.flatten(1).any(1) & far.flatten(1).any(1)).all():
            raise ValueError("Contrast requires observed positive and negative cells")
        target = (-distance/(2*CELL**2)).masked_fill(~visible,-1.e4).flatten(1).softmax(1)
        pos, neg = (logits.masked_fill(~mask, -1.e4).flatten(1).amax(1) for mask in (close, far))
        distribution = -(target*logits.flatten(1).log_softmax(1)).sum(1).mean()
        return distribution + .75*F.softplus(neg-pos+1.).mean()


def translate(frame, xy, dx, dy):
    """Translate existing rays only; newly exposed pixels stay unobserved."""
    new = xy + np.array([dx, dy],dtype=np.float32)
    if not (12 <= new[0] < 244 and 12 <= new[1] < 244):
        return frame, xy
    result = np.zeros_like(frame)
    dst_x, dst_y = slice(max(0, dx),min(256,256+dx)), slice(max(0,dy),min(256,256+dy))
    src_x, src_y = slice(max(0,-dx),min(256,256-dx)), slice(max(0,-dy),min(256,256-dy))
    result[:,dst_y,dst_x] = frame[:,src_y,src_x]
    return result, new


def batches(images, marks, ids, rng):
    selected, points = [], []
    for i in ids:
        x,y = images[i],marks[i].copy()
        if rng.random() < .5:
            x = x[:,:,::-1]
            y[0] = 255.-y[0]
        x,y = translate(x,y,*rng.integers([-56,-24],[57,25]))
        selected.append(x)
        points.append(y)
    image = torch.from_numpy(np.stack(selected)).float()/255.
    gain = torch.from_numpy(rng.uniform(.85,1.15,(len(ids),3,1,1))).float()
    return (image*gain).clamp(0.,1.)*2.-1.,torch.from_numpy(np.stack(points)).float()


def evidence(a):
    original = a.original/"dataset.json"
    prior, extra = map(read,(original,a.addition))
    if prior["schema"] != stock.SCHEMA or extra["schema"] != DUAL_VIEW:
        raise ValueError("Require observed, physically witnessed target labels")
    weights = read(a.fit)["results"][TCP_AND_JOINTS]
    left, right = prior["inputs"],extra["inputs"]
    if any(left[k]!=right[k] for k in left.keys()&right.keys()):
        raise ValueError("Original and supplemental image evidence disagrees")
    raw = a.original/"frames.npz"
    pins = left | right | fingerprints([original,a.addition,a.fit,raw,Path(__file__)])
    pins[weights["weights"]] = weights["weights_sha256"]
    require_hashes(pins)
    with np.load(raw,allow_pickle=False) as f:
        image, point = f["rgb"],f["position"]
    with np.load(extra["arrays"],allow_pickle=False) as f:
        ids = np.flatnonzero(f["supported"][:,0])
        image2, point2 = f["images"][ids,1],f["panorama_wrist_pixel"][ids,0]
    trees = np.array([r["tree"] for r in prior["rows"]]+[extra["rows"][i]["tree"] for i in ids])
    roles = np.array([r["role"] for r in prior["rows"]]+["supplemental"]*len(ids))
    split = {r:np.flatnonzero(roles==r) for r in ("train","validation","test","supplemental")}
    learn = set(trees[np.r_[split["train"],split["supplemental"]]])
    val,test = set(trees[split["validation"]]),set(trees[split["test"]])
    if len(learn)<7 or len(val)<2 or len(test)<3 or learn&val or learn&test or val&test:
        raise ValueError("Whole trees must remain independent of fit and checkpoint selection")
    return np.concatenate((image,image2)),np.concatenate((point,point2)),trees,split,pins,weights


def metrics(prediction, marks, trees):
    error = np.linalg.norm(prediction-marks,axis=-1)
    per_tree = {int(t):float(np.median(error[trees==t])) for t in sorted(set(trees))}
    wrong = np.linalg.norm(marks[:,None]-marks[None,:],axis=-1)
    wrong[trees[:,None]==trees[None,:]] = -1.
    partner = wrong.argmax(1)
    eligible = wrong[np.arange(len(wrong)),partner] > 32.
    swap_win = error < np.linalg.norm(prediction[partner]-marks,axis=-1)
    return dict(tree_median_px=float(np.median(list(per_tree.values()))), per_tree_px=per_tree,
                within24=int((error<=24).sum()), frames=len(marks),
                eligible_swaps=int(eligible.sum()), swap_wins=int((eligible&swap_win).sum()))


@torch.inference_mode()
def assessment(model, images, marks, trees, ids, device):
    model.eval()
    inp = torch.from_numpy(images[ids]).to(device).float()/127.5-1.
    centres, peaks = [], []
    for rows in inp.split(12):
        if isinstance(model, LocalContactMap):
            score = model.heat(rows)
        else:
            score = model.map(rows,torch.ones(len(rows),dtype=torch.long,device=device))
        peaks.append(stock.pixels_at(score).cpu().numpy())
        posterior = score.flatten(1).softmax(1)
        centres.append((posterior @ model.grid.flatten(1).T).cpu().numpy())
    return {role:metrics(np.concatenate(p),marks[ids],trees[ids]) for role,p in
            (("mean",centres),("peak",peaks))}


def run(a):
    images, marks, trees, split, pins, weights = evidence(a)
    validation,test = split["validation"],split["test"]
    stock_model = stock.PanoramaRGB().to(a.device)
    tensors = load_file(weights["weights"],device="cpu")
    stock_model.load_state_dict({k.removeprefix("panorama."):v for k,v in tensors.items() if k.startswith("panorama.")})
    del tensors
    before = {r:assessment(stock_model,images,marks,trees,split[r],a.device) for r in ("validation","test")}
    rng = np.random.default_rng(68143)
    torch.manual_seed(68143)
    model = LocalContactMap().to(a.device)
    opt = torch.optim.AdamW(model.parameters(),lr=.0012,weight_decay=.002)
    best, chosen, snapshot = float("inf"),0,None
    for step in range(1,a.steps+1):
        model.train()
        ids = choose(rng,split["train"],trees,7)+choose(rng,split["supplemental"],trees,5)
        frame, xy = batches(images,marks,ids,rng)
        loss = model.objective(frame.to(a.device),xy.to(a.device))
        if not bool(torch.isfinite(loss)):
            raise ValueError("Do not save a non-finite visual fit")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),4.)
        opt.step()
        if step%30==0 or step==a.steps:
            val = assessment(model,images,marks,trees,validation,a.device)
            value = .7*val["mean"]["tree_median_px"]+.3*val["peak"]["tree_median_px"]
            if value<best:
                best,chosen,snapshot = value,step,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            print(json.dumps(dict(step=step,loss=float(loss.detach()),validation_px=value)),flush=True)
    model.load_state_dict(snapshot)
    after = {r:assessment(model,images,marks,trees,split[r],a.device) for r in ("validation","test")}
    b,c = before["test"]["mean"],after["test"]["mean"]
    with torch.inference_mode():
        raw = torch.from_numpy(images[test]).to(a.device).float()/127.5-1.
        colour = metrics(stock.pixels_at(rgb_colour_logits(raw,stock_model.canvas)).cpu().numpy(), marks[test],trees[test])
    admitted = (c["tree_median_px"] <= .85*b["tree_median_px"] and c["tree_median_px"] <= colour["tree_median_px"]
                and all(c["per_tree_px"][t] <= b["per_tree_px"][t]+7. for t in b["per_tree_px"])
                and c["eligible_swaps"]>=3 and 2*c["swap_wins"]>c["eligible_swaps"]
                and after["validation"]["mean"]["tree_median_px"]<=before["validation"]["mean"]["tree_median_px"])
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    ckpt = a.output/"local_contact_map.safetensors"
    save_file(snapshot,str(ckpt),metadata={"schema":SCHEMA})
    summary = dict(admitted=admitted,selected_step=chosen,before=before,after=after,colour_test=colour,
                   training_frames=len(split["train"])+len(split["supplemental"]))
    save(a.output/"results.json",summary|dict(inputs=pins|fingerprints([ckpt]),checkpoint=str(ckpt),
        scope="Observation-only feature assessment; no VLA weights, dispatch or real world changed."))
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("original","addition","fit","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--steps",type=int,default=360)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    args = p.parse_args()
    if args.steps<30:
        p.error("Require sufficient updates for validation")
    torch.set_num_threads(2)
    run(args)
