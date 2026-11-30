"""Learn the visible stem, then score signed correction on untouched orchard trees."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .stem_axis import AxisMask, displacement, fit_visible, soft_intercept
from .stem_axis_data import archive_rows, live_rows
from .stem_center_line import DEADBAND_M


HERE = Path(__file__).resolve().parent
MODES = ("rgbd_mask","depth_mask","depth_paired")
SEEDS = (541,721,1289)
CUTOFFS = (.30,.45,.60,.75,.90)
STEPS = 180
HARM_M = .00075


def pair_list(rows):
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        if r["is_live_view"] and r["stem_points"]>=24:
            groups[(r["station"],r["angle"])].append(i)
    return [(a,b) for group in groups.values() for a,b in combinations(group,2)
            if abs(rows[a]["offset"]-rows[b]["offset"])>.0015]


def augmented(x, rng, mode):
    y = x.clone()
    if mode!="rgbd_mask":
        y[:,6:] = 0.
    else:
        contrast = torch.as_tensor(rng.uniform(.55,1.45,(len(x),1,1)),dtype=x.dtype,device=x.device)
        y[:,6] = (y[:,6]*contrast).clamp(0.,1.)
        chroma = torch.as_tensor(rng.uniform(.50,1.50,(len(x),2,1,1)),dtype=x.dtype,device=x.device)
        y[:,7:] *= chroma
        mute = torch.as_tensor(rng.random(len(x))<.20,device=x.device)
        y[mute,6:] = 0.
    return y


def solve(rows, mode, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = AxisMask().to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.0017,weight_decay=.01)
    all_x = torch.as_tensor(np.stack([r["x"] for r in rows]),device=device)
    all_masks = torch.as_tensor(np.stack([r["mask"] for r in rows]),dtype=torch.float32,device=device)
    all_offsets = torch.as_tensor([r["offset"]*1000. for r in rows],dtype=torch.float32,device=device)
    pairs = np.array(pair_list(rows))
    by_tree = Counter(r["tree"] for r in rows)
    choices = np.array([1./by_tree[r["tree"]] for r in rows])
    choices /= choices.sum()
    loss_tail = []
    for step in range(STEPS):
        sample = rng.choice(len(rows),size=4,replace=True,p=choices)
        selected = pairs[rng.choice(len(pairs),size=2)]
        indices = np.r_[sample,selected.reshape(-1)]
        x,mask,offset = all_x[indices],all_masks[indices],all_offsets[indices]
        roi = x[:,5]
        logits = net(augmented(x,rng,mode))[:,0]
        pred = torch.sigmoid(logits)
        bce = F.binary_cross_entropy_with_logits(logits,mask,reduction="none")
        weights = roi*(1.+3.*mask)
        dice = 1.-(2.*(pred*mask).sum((1,2))+1.)/((pred*roi+mask).sum((1,2))+1.)
        line = soft_intercept(pred,x)
        support = mask.sum((1,2))>=24
        loss = (weights*bce).sum()/weights.sum().clamp_min(1.)+.55*dice.mean()
        if bool(support.any()):
            loss += .14*F.smooth_l1_loss(line[support]/3.,offset[support]/3.)
        if mode=="depth_paired":
            p,q = line[4:].reshape(-1,2),offset[4:].reshape(-1,2)
            loss += .26*F.smooth_l1_loss((p[:,1]-p[:,0])/3.,(q[:,1]-q[:,0])/3.)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if step>=STEPS-12:
            loss_tail.append(float(loss.detach().cpu()))
    return net.eval(),float(np.mean(loss_tail))


def maps(models, mode, rows, device):
    all_preds = []
    with torch.inference_mode():
        for begin in range(0,len(rows),8):
            images = np.stack([r["x"] for r in rows[begin:begin+8]])
            if mode!="rgbd_mask":
                images[:,6:] = 0.
            images = torch.from_numpy(images).to(device)
            all_preds.extend(torch.stack([torch.sigmoid(net(images)[:,0]) for net in models]).mean(0).cpu().numpy())
    return all_preds


def readings(rows, maps_, cutoff):
    return [fit_visible(m,r["xyz"],r["roi"],cutoff) for r,m in zip(rows,maps_,strict=True)]


def metrics(rows, fit):
    trace = []
    for row,est in zip(rows,fit,strict=True):
        shift = displacement(est)
        offset = row["offset"]
        before,after = abs(offset),abs(offset-shift)
        trace.append(dict(key=row["key"],tree=row["tree"],angle=row["angle"],
                    truth_mm=offset*1000.,estimate_mm=est.get("offset_m",0.)*1000. if est["valid"] else None,
                    shift_mm=shift*1000.,residual_mm=after*1000.,harmful=after>before+HARM_M,
                    estimated=est["valid"],supported=row["stem_points"]>=24,raw=row["raw"],record=row["record"]))
    acted = [r for r in trace if abs(r["shift_mm"])>0.]
    needed = [r for r in trace if abs(r["truth_mm"])>=DEADBAND_M*1000.]
    errors = [abs(r["estimate_mm"]-r["truth_mm"]) for r in trace if r["estimated"]]
    labelled = Counter(r["tree"] for r in trace)
    within = sum(r["residual_mm"]<=1.5 for r in trace)
    return dict(n=len(rows),visible=sum(r["supported"] for r in trace),valid=len(errors),acted=len(acted),
                correct_direction=sum(r["truth_mm"]*r["shift_mm"]>0. for r in needed),direction_needed=len(needed),
                harmed=sum(r["harmful"] for r in trace),within_1p5mm=within,
                intercept_mae_mm=float(np.mean(errors)) if errors else None,
                residual_mae_mm=float(np.mean([r["residual_mm"] for r in trace])),
                tree_balanced_mm=float(sum(r["residual_mm"]/labelled[r["tree"]] for r in trace)/len(labelled)),trace=trace)


def choose(cal, pred):
    options = []
    for cutoff in CUTOFFS:
        score = metrics(cal,readings(cal,pred,cutoff))
        # Abstentions remain in the error denominator as zero motion.
        loss = score["tree_balanced_mm"]+.75*score["harmed"]/score["n"]
        options.append((loss,-cutoff))
    _,neg = min(options)
    return -neg


def spec(dataset, archives):
    inputs = [dataset/"protocol.json",Path(__file__),HERE/"stem_axis.py",HERE/"stem_axis_data.py",
              HERE/"stem_center_line.py",HERE.parent/"parked_scene.py",*(p/"audit.json" for p in archives)]
    return dict(scheme="signed-visible-fruit-stem-v1",inputs=fingerprints(inputs),modes=list(MODES),seeds=list(SEEDS),
                steps=STEPS,cutoffs=list(CUTOFFS),dataset=str(dataset),archives=list(map(str,archives)))


def train(dataset, archives, plan, output, device):
    train_rows,train_count,source = live_rows(dataset,"train")
    cal,cal_count,new = live_rows(dataset,"calibration")
    source.update(new)
    assignments = read(dataset/"protocol.json")["groups"]
    n = len(train_rows)
    for previous in archives:
        extra,inputs = archive_rows(previous,"train",assignments["train"])
        train_rows += extra
        source.update(inputs)
    if (len({r["tree"] for r in train_rows})<3 or len(pair_list(train_rows))<6 or
            len({r["tree"] for r in cal})<2 or not cal):
        raise ValueError("Not enough tree-disjoint open views for the registered comparison")
    output.mkdir(parents=True,exist_ok=False)
    fitted = {}
    for mode in MODES:
        models,weights,losses = [],[],[]
        for seed in SEEDS:
            net,loss = solve(train_rows,mode,seed,device)
            path = output/f"{mode}_{seed}.npz"
            with path.open("xb") as stream:
                np.savez_compressed(stream,**{k:v.detach().cpu().numpy() for k,v in net.state_dict().items()})
            models.append(net)
            weights.append(path)
            losses.append(loss)
        prob = maps(models,mode,cal,device)
        cut = choose(cal,prob)
        fitted[mode] = dict(weights=fingerprints(weights),cutoff=cut,loss=losses,
                            calibration=metrics(cal,readings(cal,prob,cut)))
        print(json.dumps(dict(mode=mode,cutoff=cut,cal_residual=fitted[mode]["calibration"]["residual_mae_mm"])),flush=True)
    save(output/"fit.json",dict(plan=fingerprints((plan,)),sources=source,train_count=train_count,calibration_count=cal_count,
             extra_training=len(train_rows)-n,shift_pairs=len(pair_list(train_rows)),models=fitted))


def load_models(config,device):
    require_hashes(config["weights"])
    nets = []
    for p in config["weights"]:
        net = AxisMask().to(device)
        with np.load(p,allow_pickle=False) as stored:
            net.load_state_dict({k:torch.from_numpy(stored[k]) for k in stored.files})
        nets.append(net.eval())
    return nets


def score(dataset, plan, trained, output, device):
    fit = read(trained)
    require_hashes(fit["plan"]|fit["sources"])
    if str(plan) not in fit["plan"]:
        raise ValueError("Fit belongs to a different registered analysis")
    test,count,source = live_rows(dataset,"test")
    if len({r["tree"] for r in test})!=len(read(dataset/"protocol.json")["groups"]["test"]):
        raise ValueError("A held-out tree lacks any registered labelled views")
    results = {"no_adjustment":metrics(test,[dict(valid=False) for _ in test]),
               "color_line":metrics(test,[r["color"] for r in test])}
    for mode,config in fit["models"].items():
        pred = maps(load_models(config,device),mode,test,device)
        results[mode] = metrics(test,readings(test,pred,config["cutoff"]))
    if output.exists():
        raise FileExistsError(output)
    save(output,dict(test_count=count,sources=source|fingerprints((trained,plan)),results=results,
                     scope="Virtual residuals at frozen offsets. No arm motion caused by these scores."))
    print(json.dumps({mode:{k:v for k,v in row.items() if k!="trace"} for mode,row in results.items()}),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("register","train","score"))
    for name in ("dataset","plan"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--archive",type=Path,action="append",default=[])
    p.add_argument("--output",type=Path)
    p.add_argument("--fit",type=Path)
    opt = p.parse_args()
    dataset,plan = opt.dataset.resolve(),opt.plan.resolve()
    archives = [p.resolve() for p in opt.archive]
    contract = spec(dataset,archives)
    if opt.action=="register" and not plan.exists():
        save(plan,contract)
        return
    if opt.action=="register" or opt.output is None or read(plan)!=contract:
        p.error("Register and keep the exact analysis first")
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic = True
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if opt.action=="train":
        train(dataset,archives,plan,opt.output.resolve(),device)
    elif opt.fit is not None:
        score(dataset,plan,opt.fit.resolve(),opt.output.resolve(),device)
    else:
        p.error("Scoring needs the frozen fit.json")


if __name__=="__main__":
    main()
