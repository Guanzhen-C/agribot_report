"""Teach panorama-conditioned approach while rehearsing the entire native task."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import orchard_overview_panorama as optics
from .continuous_dataset import sha256
from .continuous_joint_observation import TCP_AND_JOINTS,JointLayout
from .grounded_native_joint_actor import GroundedNativeJointVLA,SCHEMA
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save
from .train_coordinate_free_orchard import Portable
from .train_native_joint_panorama import weighted
from .train_orchard_panorama import panorama_inputs

APPROACH = frozenset(("launch","approach","curved_approach","close"))
SEED = 47821


def run(a):
    data = Portable(a.data,checked=True)
    joint,optical = read(a.labels),read(a.optical)
    if (not optical["admitted"] or Path(joint["source_manifest"])!=a.data/"manifest.json"
            or data.doc["overview_panorama"]!=optics.document()):
        raise ValueError("Require tested image-only detection and the exact physical action corpus")
    prior = read(a.fit)["results"][TCP_AND_JOINTS]
    require_hashes(joint["inputs"]|optical["inputs"]|
                   {prior["weights"]:prior["weights_sha256"],optical["checkpoint"]:optical["sha256"]})
    if prior["mounted_urdf_sha256"]!=sha256(a.urdf):
        raise ValueError("Use the same mounted geometry, not another vehicle or arm")
    with np.load(joint["arrays"],allow_pickle=False) as nums:
        labels,eligible = nums["labels"],nums["eligible"]
    old,pan = [weighted(data.rows,eligible,b) for b in (False,True)]
    early = np.asarray([i for i in pan[0] if data.rows[i]["stage"] in APPROACH])
    late = np.asarray([i for i in pan[0] if data.rows[i]["stage"] not in APPROACH])
    if len(early)<100 or len(late)<100:
        raise ValueError("Real panorama windows must cover both directing the arm and full fruit custody")
    e = pan[1][np.isin(pan[0],early)]
    l = pan[1][np.isin(pan[0],late)]
    layout = JointLayout.from_document(data.doc["layout"])
    model = GroundedNativeJointVLA(a.device,layout,a.urdf)
    model.initialize(Path(prior["weights"]),Path(optical["checkpoint"]))
    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    params = model.trainable()
    optimizer = torch.optim.AdamW(params,lr=a.lr)
    pins = fingerprints([a.data/"manifest.json",a.labels,a.optical,a.fit,Path(__file__),
                         Path(GroundedNativeJointVLA.condition.__code__.co_filename),
                         Path(prior["weights"]),Path(optical["checkpoint"])])
    a.output.mkdir(parents=True,exist_ok=False)
    save(a.output/"protocol.json",dict(inputs=pins,steps=a.steps,seed=SEED,
        early_real_panorama=len(early),late_real_panorama=len(late),scope="Real measured path targets only. "
        "The arm receives an internal image feature, not a target pose, segmentation ID, or stage flag."))
    for step in range(1,a.steps+1):
        ids = np.r_[rng.choice(old[0],2,p=old[1]),rng.choice(early,p=e/e.sum()),rng.choice(late,p=l/l.sum())]
        x,s,t,_ = panorama_inputs(data,ids)
        model.policy.train()
        optimizer.zero_grad(set_to_none=True)
        loss = model.flow_loss(x,s,t,labels[ids])
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Nonfinite image-conditioned flow loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
        optimizer.step()
        print(json.dumps(dict(step=step,loss=float(loss.detach()))),flush=True)
    file = a.output/"grounded_native_joint_flow.safetensors"
    model.checkpoint(file)
    model.restore(file)
    model.policy.eval()
    val = np.asarray([i for i,r in enumerate(data.rows) if r["split"]=="validation" and eligible[i]])
    val = val[np.linspace(0,len(val)-1,min(len(val),96),dtype=int)]
    errors,delta = [],[]
    with torch.no_grad():
        for b in range(0,len(val),4):
            x,s,t,target = panorama_inputs(data,val[b:b+4])
            mean = lambda enabled: model.predict_native(x,s,t,enabled=enabled,
                                              generator=torch.Generator().manual_seed(47822+b))
            enabled = np.asarray([z[0] for z in mean(True)])
            disabled = np.asarray([z[0] for z in mean(False)])
            errors.extend(np.linalg.norm((enabled-target)[:,:4,:3].sum(1),axis=1)*1000.)
            delta.extend(np.linalg.norm((enabled-disabled)[:,:4,:3].sum(1),axis=1)*1000.)
    require_hashes(pins)
    entry = prior|dict(weights=str(file),weights_sha256=sha256(file),image_only_context=SCHEMA,
                       grounding_updates=a.steps)
    save(a.output/"fit.json",dict(results={TCP_AND_JOINTS:entry}))
    comparison = dict(held_projected_prefix_mm=float(np.mean(errors)),adapter_same_noise_change_mm=float(np.mean(delta)),
                      scope="The adapter can change the native VLA output. No closed-loop success is inferred.")
    save(a.output/"comparison.json",comparison)
    print(json.dumps(comparison),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","labels","optical","fit","urdf","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--steps",type=int,default=1200)
    p.add_argument("--lr",type=float,default=2.8e-5)
    a = p.parse_args()
    if a.steps<1 or a.lr<=0.:
        p.error("Expected a positive adapter training schedule")
    torch.set_num_threads(2)
    run(a)
