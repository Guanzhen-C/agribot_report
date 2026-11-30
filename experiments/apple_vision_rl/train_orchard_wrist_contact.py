"""Compare native VLA with and without a tested image-only wrist feature."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import fit_continuous_contact_balance as contact
from .continuous_dataset import sha256
from .continuous_joint_actor import JointStateSmolVLA
from .continuous_joint_observation import TCP_AND_JOINTS, JointLayout
from .continuous_wrist_contact_actor import WristContactSmolVLA
from .fit_continuous_stem_custody import directed_losses
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save
from .train_coordinate_free_orchard import Portable


SEED = 43539
MODES = ("native_control","wrist_contact")


def fit(a):
    receipt = next(row for row in map(json.loads,(a.native/"validation.jsonl").read_text().splitlines())
                   if row["step"]==a.checkpoint_step)
    native = a.native/receipt["checkpoint"]
    wrist = read(a.optical)
    encoder = Path(wrist["checkpoint"])
    if not wrist["admitted_for_action_study"] or sha256(native)!=receipt["sha256"] or sha256(encoder)!=wrist["checkpoint_sha256"]:
        raise ValueError("Require verified native weights and a wrist encoder which passed its own unseen-tree checks")
    data = Portable(a.data,checked=True)
    layout = JointLayout.from_document(data.doc["layout"])
    ia,iv = (np.array([i for i,r in enumerate(data.rows) if r["split"]==role]) for role in ("train","validation"))
    itrees, vtrees = [{r["tree"] for r in data.rows if r["split"]==role} for role in ("train","validation")]
    if not itrees.isdisjoint(vtrees | {47,195}):
        raise ValueError("No whole-tree test evidence may supervise this arm model")
    stage = Counter(data.rows[ix]["stage"] for ix in ia)
    tree = Counter(data.rows[ix]["tree"] for ix in ia)
    weights = np.array([(2.5 if data.rows[i]["stage"]=="curved_approach" else 1.) /
                       math.sqrt(stage[data.rows[i]["stage"]]*tree[data.rows[i]["tree"]]) for i in ia])
    weights /= weights.sum()
    validation = iv[np.linspace(0,len(iv)-1,min(128,len(iv)),dtype=int)]
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    actor = WristContactSmolVLA(a.device,layout,TCP_AND_JOINTS)
    if a.device=="cuda" and not torch.cuda.is_bf16_supported():
        actor.policy.float()
        actor.actor.autocast = lambda: torch.autocast("cuda",enabled=False)
    a.output.mkdir(parents=True,exist_ok=False)
    pins = fingerprints([native,a.native/"validation.jsonl",encoder,a.optical,a.data/"manifest.json",
                         Path(__file__),Path(WristContactSmolVLA.condition.__code__.co_filename)])
    save(a.output/"protocol.json",dict(inputs=pins,steps_per_variant=a.steps,seed=SEED,
        scope="Same training and stock native actions. Only the wrist hidden feature differs, never a scene pose."))

    def score(active):
        errors, shifts = [],[]
        actor.policy.eval()
        with torch.no_grad():
            for i in range(0,len(validation),a.batch):
                ids = validation[i:i+a.batch]
                x,s,text,y = data.batch(ids)
                gen = lambda: torch.Generator().manual_seed(SEED+i)
                prediction = actor.predict(x,s,text,generator=gen(),active=active)
                errors.extend(np.linalg.norm((prediction-y)[:,:4,:3].sum(1),axis=1)*1000.)
                if active:
                    plain = actor.predict(x,s,text,generator=gen(),active=False)
                    shifts.extend(np.linalg.norm((prediction-plain)[:,:4,:3].sum(1),axis=1)*1000.)
        return dict(four_step_endpoint_mm=float(np.mean(errors)),
                    optical_intervention_delta_mm=float(np.mean(shifts)) if shifts else 0.)

    results = {}
    for branch in MODES:
        active = branch=="wrist_contact"
        actor.load_reference(native,encoder)
        rng = np.random.default_rng(SEED)
        torch.manual_seed(SEED)
        optimizer = torch.optim.AdamW(actor.trainable(),lr=3.e-5)
        with patch.object(contact,"losses_on_clean",directed_losses):
            for step in range(1,a.steps+1):
                actor.policy.train()
                optimizer.zero_grad(set_to_none=True)
                views,state,text,teacher = data.batch(rng.choice(ia,size=a.batch,p=weights))
                with actor.condition(views,active=active):
                    loss = contact.constrained_flow(actor,views,state,text,teacher)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Nonfinite native action training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.trainable(),5.,error_if_nonfinite=True)
                optimizer.step()
                print(json.dumps(dict(method=branch,step=step,train_loss=float(loss.detach()))),flush=True)
        file = (a.output/f"{branch}.safetensors").resolve()
        if active:
            actor.checkpoint(file)
            actor.restore(file)
        else:
            JointStateSmolVLA.checkpoint(actor,file)
            JointStateSmolVLA.restore(actor,file)
        record = dict(weights=str(file),weights_sha256=sha256(file),input_contract=actor.input_contract,
                      validation=score(active))
        results[branch] = record
        save(a.output/f"fit_{branch}.json", dict(results={TCP_AND_JOINTS:record}))
        print(json.dumps(dict(method=branch,validation=record["validation"])),flush=True)
    require_hashes(pins)
    save(a.output/"comparison.json",dict(methods=results,inputs=pins,
        scope="Offline VLA action check. Only closed-loop contact, stem release and tray evidence can prove a pick."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","native","optical","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--checkpoint-step",type=int,default=10000)
    p.add_argument("--steps",type=int,default=1000)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args = p.parse_args()
    if min(args.steps,args.batch,args.checkpoint_step)<=0:
        p.error("Require a positive and matched action-training schedule")
    fit(args)
