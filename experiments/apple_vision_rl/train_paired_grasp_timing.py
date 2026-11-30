"""Teach the native VLA when to close, without a separate runtime classifier."""

import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import train_native_wrist_reserve as wrist
from .build_paired_grasp_timing import SCHEMA
from .continuous_chunk import EXECUTE_STEPS,MAX_GAP_M
from .continuous_smolvla import ACTION,OBS_LANGUAGE_ATTENTION_MASK,OBS_LANGUAGE_TOKENS
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read
from .train_coordinate_free_orchard import Portable
from .train_orchard_panorama import panorama_inputs


def max_closing(actions,opening):
    return (opening[:,None]-(actions[:,:EXECUTE_STEPS,6]+1.)*(.5*MAX_GAP_M)).max(dim=1).values


def jaw_pair(estimate,teacher,opening):
    if len(estimate)%2:
        raise ValueError("Every closure must be matched to a real open-approach observation")
    got = max_closing(estimate,opening)*1000.
    desired = max_closing(teacher,opening)*1000.
    contrast = (desired[::2]-desired[1::2]).clamp(1.3,6.)*.73
    wrong_time = F.relu(got[1::2]-(desired[1::2]+.5))
    not_closed = F.relu(.80*desired[::2]-got[::2])
    ordering = F.relu(contrast-(got[::2]-got[1::2]))
    return (F.smooth_l1_loss(wrong_time/3.,torch.zeros_like(wrong_time),beta=.50)+
            F.smooth_l1_loss(not_closed/3.,torch.zeros_like(not_closed),beta=.50)+
            .65*F.smooth_l1_loss(ordering/3.,torch.zeros_like(ordering),beta=.50))


def pair_flow(model,images,state,text,actions):
    data = model.batch(images,state,text)
    data[ACTION] = torch.from_numpy(actions).to(model.actor.device)
    policy,core = model.policy,model.policy.model
    teacher = policy.prepare_action(data)
    noise = core.sample_noise(teacher[::2].shape,teacher.device).repeat_interleave(2,dim=0)
    time = (.80+.18*torch.rand(len(images)//2,device=teacher.device)).repeat_interleave(2)
    outputs = []
    hook = core.action_out_proj.register_forward_hook(lambda _m,_i,out:outputs.append(out))
    try:
        with model.condition(images),model.actor.autocast():
            rgb,mask = policy.prepare_images(data)
            loss = core(rgb,mask,data[OBS_LANGUAGE_TOKENS],data[OBS_LANGUAGE_ATTENTION_MASK],
                        policy.prepare_state(data),teacher,noise=noise,time=time)
    finally:
        hook.remove()
    if len(outputs)!=1 or outputs[0].shape!=teacher.shape:
        raise RuntimeError("The active model must supervise its actual existing flow field")
    y = teacher[...,:7]
    estimate = y+time[:,None,None]*(noise[...,:7]-y-outputs[0][...,:7].float())
    opening = torch.as_tensor(state[:,7],device=y.device,dtype=torch.float32)
    semantic = jaw_pair(estimate,y,opening)
    imitation = F.smooth_l1_loss(estimate[:,:EXECUTE_STEPS],y[:,:EXECUTE_STEPS],beta=.2)
    return .45*semantic+.25*imitation+.10*loss[...,:7].float().mean(),semantic


def run(a):
    pair,labels = read(a.pairs),read(a.labels)
    manifest = a.data/"manifest.json"
    source = read(manifest)
    pins = pair["inputs"]|labels["inputs"]|fingerprints([a.pairs,a.labels,manifest,Path(__file__)])
    require_hashes(pins)
    if (pair["schema"]!=SCHEMA or Path(labels["source_manifest"])!=manifest or str(manifest) not in pair["inputs"]
            or pair["inputs"].get(str(a.labels))!=pins[str(a.labels)]):
        raise ValueError("Different native image/action witnesses cannot supervise the pair loss")
    train = {r["tree"] for r in source["rows"] if r["split"]=="train"}
    held = {r["tree"] for r in source["rows"] if r["split"]!="train"}
    pairs = defaultdict(lambda:defaultdict(list))
    with np.load(labels["arrays"],allow_pickle=False) as f:
        actions,eligible = f["labels"],f["eligible"]
    for r in pair["pairs"]:
        close,approach = r["ready"],r["earlier"]
        if (r["tree"] not in train-held or not eligible[[close,approach]].all() or
                any((source["rows"][i]["split"],source["rows"][i]["tape"],source["rows"][i]["tree"])!=
                    ("train",r["tape"],r["tree"]) for i in (close,approach))):
            raise ValueError("A timing pair must be from a real original training stop only")
        pairs[r["kind"]][r["tree"]].append((close,approach))
    if set(pairs)!={"near","far"}:
        raise ValueError("Timing supervision must include nearby approach and distant premature closure")
    data = Portable(a.data,checked=True)
    rng = np.random.default_rng(54008)
    old_flow,save = wrist.wrist_flow,wrist.save
    steps = 0

    def augmented(model,arm,images,state,text,targets):
        nonlocal steps
        steps += 1
        base,reserve = old_flow(model,arm,images,state,text,targets)
        kind = "near" if steps%2 else "far"
        eligible_ids = np.asarray(wrist.stock.choose(rng,pairs[kind]))
        xx,ss,words,_ = panorama_inputs(data,eligible_ids)
        grasp,semantic = pair_flow(model,xx,ss,words,actions[eligible_ids])
        if steps==1 or steps%20==0:
            print(f"{{\"pair_step\":{steps},\"paired_jaw_loss\":{semantic.detach().item():.8f}}}",flush=True)
        return base+.65*grasp,reserve

    def export(path,doc):
        if path.name=="protocol.json":
            doc |= dict(paired_grasp_timing=True,paired_windows=pair["kind_counts"],
                inputs=doc["inputs"]|pins,paired_noise_and_time=True)
        if path.name=="fit.json":
            require_hashes(pins)
            doc["results"][wrist.TCP_AND_JOINTS]["paired_timing_updates"] = steps
        return save(path,doc)

    with patch.object(wrist,"wrist_flow",augmented),patch.object(wrist,"save",export):
        wrist.train(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","labels","fit","branch","shift-evidence","urdf","wrist","pairs","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--steps",type=int,default=280)
    p.add_argument("--lr",type=float,default=8.e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    if a.steps<=0 or a.lr<=0.:
        p.error("Invalid positive adaptation schedule")
    torch.set_num_threads(2)
    run(a)
