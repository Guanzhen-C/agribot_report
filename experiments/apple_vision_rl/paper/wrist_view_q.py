"""Finite-horizon offline deep Q learning over rendered wrist observations."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from parked_scene import CAMERA, TCP
from .active_views import FEATURE_DIM, observation_features
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .fruit_target import BIND_RADIUS_M, LITE6_SHOULDER
from .joint_stations import read, save
from .wrist_view_geometry import HYPOTHESES, corroborates, gaze


ACTIONS = tuple(range(len(HYPOTHESES)))
HORIZON = 3
DISCOUNT = .94
SEEDS = (319,467,773)
WIDTH = FEATURE_DIM+len(ACTIONS)+14
SCHEMA = "wrist-view-fqi-v1"


@dataclass(frozen=True)
class Episode:
    tree: int
    cue: list
    visible_in_front: bool
    front_features: np.ndarray
    expected_cameras: list
    views: dict
    target: list  # Evaluation label only. Never used for proposals, acquisition or features.


def admission(views, history):
    if len(history)<2:
        return None
    now = views.get(history[-1])
    if now is None or now["target"] is None:
        return None
    for index in history[:-1]:
        then = views.get(index)
        if then is not None and then["target"] is not None and corroborates(
                then|dict(stamp_ns=0),now|dict(stamp_ns=1)):
            # The immutable probe views are replayed in hypothetical chronological order.
            return then["target"],now["target"]
    return None


def result(e, history):
    pair = admission(e.views,history)
    if pair is None:
        return "seek"
    return "correct" if all(math.dist(r["center_in_base"],e.target)<=BIND_RADIUS_M for r in pair) else "wrong"


def travel(e, history, action):
    # First action has a common one-move cost; reference positions come from the input cue and calibrated mount.
    return math.dist(e.expected_cameras[history[-1]],e.expected_cameras[action]) if history else .16


def features(e, history, action, visual):
    v = e.views.get(history[-1]) if history else None
    source = v["features"] if v is not None else e.front_features if not history else np.zeros(FEATURE_DIM)
    used = [float(i in history) for i in ACTIONS]
    yaw,height = HYPOTHESES[action]
    cy,ch = HYPOTHESES[history[-1]] if history else (0.,0.)
    confidence = v["target"]["confidence"] if v is not None and v["target"] is not None and visual else 0.
    x = np.asarray([*(source if visual else np.zeros(FEATURE_DIM)),*used,*e.cue, float(not history),
                    (HORIZON-len(history))/HORIZON,yaw/60.,height/.15,cy/60.,ch/.15,
                    travel(e,history,action),confidence,float(v is not None),
                    float(e.visible_in_front and visual),1.],dtype=np.float32)
    if x.shape!=(WIDTH,) or not np.isfinite(x).all():
        raise ValueError("Invalid finite-horizon wrist observation")
    return x


def episodes(directory):
    p,summary = directory/"protocol.json",directory/"summary.json"
    cfg, capture = read(p),read(summary)
    require_hashes(cfg["inputs"])
    if capture["protocol_sha256"]!=file_hash(p) or cfg["actions"]!=[list(a) for a in HYPOTHESES]:
        raise ValueError("Different archive or unregistered action hypotheses")
    frames = {(r["tree"],r["action"]):r for r in capture["records"]}
    if len(frames)!=len(capture["records"]):
        raise ValueError("Duplicate native probe view")
    folds, used = defaultdict(list),fingerprints([p,summary,Path(__file__)])
    seen = set()
    for c in cfg["cases"]:
        tree = c["tree"]
        front_path = Path(c["front_path"])
        if tree in seen:
            raise ValueError("Tree duplicated across optical folds")
        seen.add(tree)
        require_hashes({str(front_path):c["front_sha256"]})
        used[str(front_path)] = c["front_sha256"]
        with np.load(front_path,allow_pickle=False) as raw:
            x = observation_features(raw["depth_m"],raw["probability"],c["front_candidates"])
        result_views, poses = {}, []
        for action in ACTIONS:
            record = frames.pop((tree,action))
            tcp,q = gaze(c["cue"],np.asarray(LITE6_SHOULDER),HYPOTHESES[action],0.)
            poses.append(tcp+Rotation.from_quat(q).apply(CAMERA-TCP))
            if "path" not in record:
                continue
            path = Path(record["path"])
            if not path.resolve().is_relative_to(directory):
                raise ValueError("Optical archive escaped the native capture")
            require_hashes({str(path):record["sha256"]})
            used[str(path)] = record["sha256"]
            with np.load(path,allow_pickle=False) as image:
                if not np.allclose(image["camera_in_base"],record["camera"],atol=1e-10):
                    raise ValueError("Archive and measured camera placement disagree")
                result_views[action] = dict(target=record["candidate"],camera=record["camera"],features=image["features"])
        folds[c["split"]].append(Episode(tree,c["cue"],c["observed_front"],x,poses,result_views,c["true_center_in_base"]))
    if frames or set(folds)!={"train","validation","holdout"}:
        raise ValueError("Capture and frozen episode census differ")
    return folds, used


def transitions(cases):
    levels = defaultdict(list)
    for e in cases:
        for t in range(HORIZON):
            for h in itertools.permutations(ACTIONS,t):
                if any(admission(e.views,h[:j]) for j in range(1,t+1)):
                    continue
                for a in ACTIONS:
                    if a in h:
                        continue
                    after = h+(a,)
                    state = result(e,after)
                    signal = {"seek":0.,"correct":1.,"wrong":-1.}[state]
                    amount = signal-.045-.20*travel(e,h,a)-.06*(a not in e.views)
                    levels[HORIZON-t].append((e,h,a,after,amount,state))
    return levels


def net():
    return nn.Sequential(nn.Linear(WIDTH,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))


def train(levels, visual, seed):
    learned, losslog = {}, []
    for remaining in range(1,HORIZON+1):
        rows = levels[remaining]
        x = torch.from_numpy(np.stack([features(e,h,a,visual) for e,h,a,_,_,_ in rows]))
        y = np.array([r[4] for r in rows],dtype=np.float32)
        if remaining>1:
            future, offsets = [], []
            for i,(e,_,_,after,_,status) in enumerate(rows):
                if status!="seek":
                    continue
                options = [features(e,after,j,visual) for j in ACTIONS if j not in after]
                offsets.append((i,len(future),len(options)))
                future.extend(options)
            if future:
                with torch.no_grad():
                    v = learned[remaining-1](torch.from_numpy(np.stack(future))).squeeze(1).clamp(-1.3,1.).numpy()
                for i,start,n in offsets:
                    y[i] += DISCOUNT*v[start:start+n].max()
        y = torch.from_numpy(y)
        torch.manual_seed(seed+remaining)
        model = net()
        opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.015)
        for _ in range(130):
            opt.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(model(x).squeeze(1),y,beta=.18)
            if not torch.isfinite(loss):
                raise RuntimeError("Offline Q fit became nonfinite")
            loss.backward()
            opt.step()
        learned[remaining] = model.eval()
        losslog.append(dict(remaining=remaining,n=len(rows),loss=float(loss.detach())))
    return learned,losslog


@torch.no_grad()
def act(model, e, history, legal, visual):
    available = torch.from_numpy(np.stack([features(e,history,i,visual) for i in legal]))
    return legal[int(model[HORIZON-len(history)](available).squeeze(1).argmax())]


def replay(prog, cases):
    rows = []
    for e in cases:
        h,walk,status = (),0.,"seek"
        for _ in range(HORIZON):
            legal = [i for i in ACTIONS if i not in h]
            i = prog(e,h,legal)
            if i not in legal:
                raise ValueError("Repeated or unregistered camera intervention")
            walk += travel(e,h,i)
            h += (i,)
            status = result(e,h)
            if status!="seek":
                break
        rows.append(dict(tree=e.tree,action_order=h,movement_m=walk,result=status,front_observed=e.visible_in_front))
    return dict(cases=len(rows),outcomes=dict(Counter(r["result"] for r in rows)),
                fixed_camera_miss_outcomes=dict(Counter(r["result"] for r in rows if not r["front_observed"])),rows=rows)


def run(data, output):
    folds,files = episodes(data)
    output.mkdir(parents=True,exist_ok=False)
    levels = transitions(folds["train"])
    table = {fold:{"fixed_order":replay(lambda e,h,legal:legal[0],cases)} for fold,cases in folds.items()}
    settings = []
    for tag,images in (("geometry",False),("rgbd",True)):
        for seed in SEEDS:
            checkpoint,log = train(levels,images,seed)
            name = f"{tag}_{seed}"
            file = output/(name+".npz")
            tensors = {f"horizon_{r}_{key}":val.detach().numpy() for r,net_ in checkpoint.items()
                       for key,val in net_.state_dict().items()}
            np.savez_compressed(file,**tensors,schema=SCHEMA,use_vision=images,actions=HYPOTHESES)
            settings.append(dict(variant=tag,seed=seed,loss=log,model=str(file),sha256=file_hash(file)))
            for fold,cases in folds.items():
                table[fold][name] = replay(lambda e,h,ls:act(checkpoint,e,h,ls,images),cases)
    save(output/"scores.json",dict(schema=SCHEMA,inputs=files,settings=settings,results=table,
         scope="Pilot fitted-Q replay of actual camera frames only. No learned action has been executed on a moving arm."))
    print(json.dumps({f:{k:v["outcomes"] for k,v in t.items()} for f,t in table.items()}),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    run(a.data,a.output)


if __name__=="__main__":
    main()
