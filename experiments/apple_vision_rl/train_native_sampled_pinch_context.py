"""Teach the native VLA different responses to visually loaded and empty low jaws."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import train_native_visual_motion_pairs as curriculum
from .build_native_confirmed_grasp_hold import SCHEMA as HOLD
from .build_native_empty_reopen_windows import PERTURBED, SCHEMA as REOPEN
from .continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_GAP_M
from .continuous_joint_observation import TCP_AND_JOINTS
from .fit_continuous_launch_balance import PROMPT
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read


SCHEMA = "paired-sampled-native-empty-versus-loaded-pinch-v1"


def read_bank(file,schema,a):
    d = read(file)
    pins = fingerprints([file,a.data/"manifest.json",a.urdf])
    path = Path(d["arrays"])
    if (d["schema"]!=schema or str(path) not in d["inputs"] or any(d["inputs"].get(k)!=v for k,v in pins.items()
                                                            if k!=str(file))):
        raise ValueError("Actual grasp context must preserve the original camera layout and mounted arm")
    pins |= d["inputs"]
    require_hashes(pins)
    base = read(a.data/"manifest.json")["rows"]
    held = {r["tree"] for r in base if r["split"]!="train"}
    train = {(r["site"],r["tree"]) for r in base if r["split"]=="train" and r["tree"] not in held}
    rows,groups,unique = d["rows"],defaultdict(list),set()
    for i,r in enumerate(rows):
        key = (r["proof"],r["stamp_ns"])
        if (r["site"],r["tree"]) not in train or key in unique or r["proof"] not in pins:
            raise ValueError("No repeated, held, or unobserved grasp state may supervise the actor")
        unique.add(key)
        groups[r["tree"]].append(i)
    with np.load(path,allow_pickle=False) as z:
        img,s,y = (z[k] for k in ("images","state","actions"))
    n = len(rows)
    if ((img.shape,s.shape,y.shape)!=((n,2,3,256,256),(n,14),(n,HORIZON,7)) or img.dtype!=np.uint8 or
            not np.isfinite(s).all() or not np.isfinite(y).all() or not ((.001<=s[:,7])&(s[:,7]<=.008)).all() or
            len(groups)<2 or min(map(len,groups.values()))<2):
        raise ValueError("Require measured low-aperture states on distinct original training trees")
    gap = (1.+y[:,:EXECUTE_STEPS,6])*.5*MAX_GAP_M
    if ((schema==REOPEN and ((gap[:,-1]-s[:,7]<.003-1.e-6).any() or (gap.min(axis=1)<s[:,7]-.000701).any())) or
            (schema==HOLD and (gap>.008001).any())):
        raise ValueError("The motor commands do not actually show the declared open or hold behavior")
    weights = np.asarray([.60 if r.get("origin")==PERTURBED else 1. for r in rows])
    return (img,s,y,groups,weights),pins


def aperture_match(reopen,hold):
    matched = {}
    for tree,rows in reopen[3].items():
        if tree not in hold[3]:
            raise ValueError("Each empty pinch training tree needs its own fully witnessed holding controls")
        same = np.asarray(hold[3][tree])
        for i in rows:
            # Match the actual aperture, so low jaw feedback alone cannot explain the desired action.
            delta = np.abs(hold[1][same,7]-reopen[1][i,7])
            closest = same[np.argsort(delta)[:4]]
            compatible = closest[np.abs(hold[1][closest,7]-reopen[1][i,7])<=.003]
            if compatible.size:
                matched.setdefault(tree,[]).append((i,compatible))
    if set(matched)!=set(reopen[3]):
        raise ValueError("Require genuinely comparable low open/hold starts on every recovery tree")
    return matched


def pinch_terms(initial,proposal,teacher):
    """Indices: 0 is an empty gripper, 1 is physical custody. All inputs are SI gaps."""
    if initial.shape!=(2,) or proposal.shape!=teacher.shape or proposal.shape!=(2,EXECUTE_STEPS):
        raise ValueError("Expect two simultaneously learned immediate gripper responses")
    delta = proposal[:,-1]-initial
    reference = teacher[:,-1]-initial
    common = .004
    reopen = (F.relu(.85*reference[0]-delta[0])/common).square()
    keep = F.smooth_l1_loss(proposal[1]/common,teacher[1]/common,beta=.30)
    excess = F.relu((proposal[1]-teacher[1]-.0015)/common).square().mean()
    causal = (F.relu(.80*(reference[0]-reference[1])-(delta[0]-delta[1]))/common).square()
    return .40*reopen+.30*(keep+excess)+.30*causal, (delta[0],delta[1],causal)


def run(a):
    neg,pins = read_bank(a.reopen,REOPEN,a)
    pos,other = read_bank(a.closed_custody,HOLD,a)
    if any(pins[k]!=other[k] for k in pins.keys() & other.keys()):
        raise ValueError("The physical recovery and holding banks disagree")
    pins |= other | fingerprints([Path(__file__)])
    pairs = aperture_match(neg,pos)
    unpaired = {tree:sorted(set(neg[3][tree])-{i for i,_ in events}) for tree,events in pairs.items()}
    unpaired = {tree:rows for tree,rows in unpaired.items() if rows}
    stock = curriculum.whole.baseline.pinch.full
    prior,save = stock.wrist_flow,stock.save
    rng = np.random.default_rng(72221)
    tree_counts = Counter()
    direct_counts = Counter()
    trees = sorted(pairs)
    n = 0

    def learn(model,arm,frames,state,prompt,actions):
        nonlocal n
        old,parts = prior(model,arm,frames,state,prompt,actions)
        n += 1
        if unpaired and n%24==11:
            # Do not use an aperture-mismatched example as evidence for a grasp-context contrast.
            available = sorted(unpaired)
            tree = available[(n//24)%len(available)]
            i = [int(rng.choice(unpaired[tree]))]
            rgb,measured,recorded = (neg[k][i] for k in range(3))
            worker = curriculum.whole.baseline.reserve.sampled_actions
            generated = worker(model,rgb,measured,[PROMPT],torch.Generator().manual_seed(int(rng.integers(2**31))))
            target = generated.new_tensor(recorded,dtype=torch.float32)
            pred,known = ((v[:,EXECUTE_STEPS-1,6]+1.)*.5*MAX_GAP_M for v in (generated.float(),target))
            begin = generated.new_tensor(measured[:,7],dtype=torch.float32)
            jaw = (F.relu(.85*(known-begin)-(pred-begin))/.004).square().mean()
            tracking,_ = curriculum.whole.handoff_loss(arm,measured,generated,recorded)
            direct_counts[tree] += 1
            print(json.dumps(dict(step=n,unpaired_empty_tree=tree,jaw_loss=float(jaw.detach()))),flush=True)
            return old+float(neg[4][i[0]])*(.35*jaw+.25*tracking),parts
        if n%12!=4:
            return old,parts
        tree = trees[(n//12)%len(trees)]
        options = pairs[tree]
        i,choices = options[int(rng.integers(len(options)))]
        j = int(rng.choice(choices))
        rgb,measured,recorded = (np.stack((neg[k][i],pos[k][j])) for k in range(3))
        generated = curriculum.whole.baseline.same_noise_pair(model,rgb,measured,int(rng.integers(2**31)))
        target = torch.as_tensor(recorded,device=generated.device,dtype=torch.float32)
        begin = generated.new_tensor(measured[:,7],dtype=torch.float32)
        pred,known = ((v[:,:EXECUTE_STEPS,6]+1.)*.5*MAX_GAP_M for v in (generated.float(),target))
        grip,(opening,loaded,contrast) = pinch_terms(begin,pred,known)
        motion,_ = curriculum.whole.handoff_loss(arm,measured,generated,recorded)
        tree_counts[tree] += 1
        print(json.dumps(dict(step=n,physical_pinch_context_tree=tree,pinch_loss=float(grip.detach()),
                              empty_open_delta_mm=float(opening.detach())*1000.,loaded_delta_mm=float(loaded.detach())*1000.,
                              contrast=float(contrast.detach()))),flush=True)
        sample_weight = float(neg[4][i])
        return old+sample_weight*(.48*grip+.34*motion),parts

    def signed(path,doc):
        if path.name=="protocol.json":
            if any(doc["inputs"][k]!=pins[k] for k in pins.keys() & doc["inputs"].keys()):
                raise ValueError("New supervision must not alter the established signed data")
            doc |= dict(inputs=doc["inputs"]|pins,physical_pinch_context=SCHEMA,
                        same_tree_aperture_matches={k:len(v) for k,v in pairs.items()},extra_inference_fields=False,
                        measured_intervention_examples=int((neg[4]<1.).sum()),
                        single_role_empty_examples={k:len(v) for k,v in unpaired.items()})
        if path.name=="fit.json":
            require_hashes(pins)
            if set(tree_counts)!=set(trees) or min(tree_counts.values())<3:
                raise ValueError("Both real aperture behaviors must be trained across the admitted trees")
            if set(direct_counts)!=set(unpaired):
                raise ValueError("Unmatched physical reopening must contribute only its own measured behavior")
            doc["results"][TCP_AND_JOINTS] |= dict(physical_pinch_context=SCHEMA,pinch_updates=tree_counts,
                                                 single_role_reopen_updates=direct_counts)
        return save(path,doc)

    with patch.object(stock,"wrist_flow",learn),patch.object(stock,"save",signed):
        curriculum.run(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","labels","fit","branch","shift-evidence","urdf","wrist","axis","joint4","local-pinch",
              "continuation","handoffs","direct","shifted-data","shifted-labels","pairs","camera-handoffs",
              "reopen","closed-custody","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--visited",type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--steps",type=int,default=360)
    p.add_argument("--lr",type=float,default=5.e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    if a.steps<180 or a.lr<=0.:
        p.error("Require optimization of the full harvest curriculum and both physical pinch states")
    torch.set_num_threads(2)
    run(a)
