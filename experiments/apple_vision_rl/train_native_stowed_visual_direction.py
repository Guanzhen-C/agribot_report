"""Train different departures from similar measured arm poses using the panorama itself."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import train_native_far_wrist_recovery as whole
from .continuous_chunk import EXECUTE_STEPS,HORIZON
from .continuous_joint_observation import TCP_AND_JOINTS
from .export_stowed_launch_direction_pairs import SCHEMA as EVIDENCE
from .fit_continuous_launch_balance import PROMPT
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read


SCHEMA = "native-vla-matched-visual-departure-v1"


def directional_terms(authentic, measured, alternate):
    wanted = measured[0]-measured[1]
    size = wanted.square().sum().clamp_min(.012**2)
    between = ((authentic[0]-authentic[1])*wanted).sum()/size
    changed = ((authentic[0]-alternate)*wanted).sum()/size
    pair = F.relu(.70-between).square()
    counterfactual = F.relu(.26-changed).square()
    recorded = F.smooth_l1_loss(authentic/.020,measured/.020,beta=.35)
    return .43*recorded+.31*pair+.26*counterfactual,(between,changed)


def bank(a):
    d = read(a.launch_direction)
    manifest = a.data/"manifest.json"
    needed = fingerprints([manifest,a.urdf])
    pins = d["inputs"]|fingerprints([a.launch_direction,Path(__file__)])
    if (d["schema"]!=EVIDENCE or d["arrays"] not in pins or any(d["inputs"].get(k)!=v for k,v in needed.items())):
        raise ValueError("Require the unchanged camera/arm and physically witnessed direction contrasts")
    require_hashes(pins)
    rows = d["rows"]
    allowed = {(r["site"],r["tree"]) for r in read(manifest)["rows"] if r["split"]=="train"}
    excluded = {r["tree"] for r in read(manifest)["rows"] if r["split"]!="train"}
    if any((r["site"],r["tree"]) not in allowed or r["tree"] in excluded for r in rows) or len({
            (r["tape"],r["stamp_ns"]) for r in rows})!=len(rows):
        raise ValueError("No duplicate or held visual pose may be supervised")
    with np.load(d["arrays"],allow_pickle=False) as z:
        x,s,y,m,pairs = (z[k] for k in ("images","state","actions","physical_delta_m","pairs"))
    n = len(rows)
    if ((x.shape,s.shape,y.shape,m.shape)!=((n,2,3,256,256),(n,14),(n,HORIZON,7),(n,3)) or x.dtype!=np.uint8 or
            any(not np.isfinite(a).all() for a in (s,y,m)) or pairs.ndim!=2 or pairs.shape[1]!=2 or
            not np.issubdtype(pairs.dtype,np.integer) or (pairs<0).any() or (pairs>=n).any()):
        raise ValueError("The camera and command contract must stay exactly the same")
    groups = defaultdict(list)
    for i,j in pairs:
        if (np.max(abs(s[i,8:]-s[j,8:]))>.10 or abs(s[i,7]-s[j,7])>.0015 or
                m[i,1]>=-.002 or m[j,1]<=.002 or np.linalg.norm(m[i]-m[j])<.012 or rows[i]["tree"]==rows[j]["tree"]):
            raise ValueError("A pair must use different trees and actual contrasting open departures")
        groups[rows[i]["tree"],rows[j]["tree"]].append((int(i),int(j)))
    if min(len({key[k] for key in groups}) for k in (0,1))<3:
        raise ValueError("Do not learn a direction from only a single training tree")
    return x,s,y,m,groups,rows,pins


def run(a):
    x,s,y,m,groups,rows,pins = bank(a)
    previous_course = whole.active
    reserve = previous_course.advance.recovery.sampled.reserve
    stock = previous_course.advance.recovery.sampled.pinch.full
    old,save = stock.wrist_flow,stock.save
    keys = sorted(groups)
    counts = Counter()
    rng = np.random.default_rng(80871)
    step = 0

    def learn(model,arm,views,feedback,text,commands):
        nonlocal step
        loss,stats = old(model,arm,views,feedback,text,commands)
        step += 1
        if step%24!=11:
            return loss,stats
        i = step//24
        match = keys[i%len(keys)]
        pool = groups[match]
        pair = list(pool[int(rng.integers(len(pool)))])
        if (i//len(keys)+i%len(keys))%2:
            pair.reverse()
        rgb,joint = x[pair],s[pair]
        changed = rgb[:1].copy()
        changed[:,1] = rgb[1,1]
        seed = int(rng.integers(2**31))
        requested = [reserve.sampled_actions(model,image,state,[PROMPT],torch.Generator().manual_seed(seed))
                     for image,state in ((rgb[:1],joint[:1]),(rgb[1:],joint[1:]),(changed,joint[:1]))]
        motion = torch.cat(requested)
        q = motion.new_tensor(joint[[0,1,0],8:],dtype=torch.float32)
        before,_ = arm(q)
        after,_ = arm(arm.joints(q,motion[:,:EXECUTE_STEPS]))
        displacement = after[:,-1]-before
        alignment,(between,camera) = directional_terms(displacement[:2],q.new_tensor(m[pair]),displacement[2])
        actions,_ = previous_course.optics.curriculum.whole.handoff_loss(arm,joint,motion[:2],y[pair])
        aperture = previous_course.optics.curriculum.keep_open_loss(motion[:2])
        counts[str(match)] += 1
        print(json.dumps(dict(step=step,visual_launch_trees=match,matched_direction=float(between.detach()),
               causal_panorama_direction=float(camera.detach()),launch_loss=float(alignment.detach()))),flush=True)
        weight = .67 if any(rows[i]["auxiliary_partial"] for i in pair) else 1.
        return loss+weight*(.67*alignment+.29*actions+.21*aperture),stats

    def signed(path,doc):
        if path.name=="protocol.json":
            if any(pins[k]!=doc["inputs"][k] for k in pins.keys()&doc["inputs"].keys()):
                raise ValueError("A locked original source changed")
            doc |= dict(inputs=doc["inputs"]|pins,stowed_visual_direction=SCHEMA,
                        directional_tree_pairs=[list(k) for k in keys],counterfactual_images_training_only=True)
        if path.name=="fit.json":
            require_hashes(pins)
            if set(counts)!={str(k) for k in keys} or min(counts.values())<3:
                raise ValueError("Train throughout all physical visual pairs before sealing weights")
            doc["results"][TCP_AND_JOINTS] |= dict(stowed_visual_direction=SCHEMA,directional_pair_updates=counts)
        return save(path,doc)

    with patch.object(stock,"wrist_flow",learn),patch.object(stock,"save",signed):
        whole.run(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","labels","fit","branch","shift-evidence","urdf","wrist","axis","joint4","local-pinch",
              "continuation","handoffs","direct","shifted-data","shifted-labels","pairs","camera-handoffs","fifth",
              "stem-progress","large-pinch","post-turn","far-wrist","launch-direction","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--visited",type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--steps",type=int,default=720)
    p.add_argument("--lr",type=float,default=3.5e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    if a.steps<720 or a.lr<=0.:
        p.error("Retain all close, load, release and stow training")
    torch.set_num_threads(2)
    run(a)
