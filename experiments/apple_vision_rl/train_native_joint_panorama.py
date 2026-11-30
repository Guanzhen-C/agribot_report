"""Fit the native output manifold using the same VLA observations and physical demonstrations."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import native_joint_actor, native_joint_chunk, orchard_overview_panorama as optics
from .continuous_dataset import sha256
from .continuous_joint_observation import TCP_AND_JOINTS,JointLayout
from .native_joint_actor import NativeJointSmolVLA
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read,save
from .train_coordinate_free_orchard import Portable
from .train_orchard_panorama import panorama_inputs


def weighted(doc,mask,panorama):
    ids = np.asarray([i for i,(r,ok) in enumerate(zip(doc,mask,strict=True)) if ok and
                     r["split"]=="train" and (r["scope"]==optics.SCOPE)==panorama])
    if len(ids)<240:
        raise ValueError("Need original image-conditioned motions on both sides of the camera expansion")
    stages = Counter(doc[i]["stage"] for i in ids)
    trees = Counter(doc[i]["tree"] for i in ids)
    prob = np.asarray([1./math.sqrt(stages[doc[i]["stage"]]*trees[doc[i]["tree"]]) for i in ids])
    return ids,prob/prob.sum()


def train(a):
    data = Portable(a.data,checked=True)
    labels = read(a.labels)
    if (labels["schema"]!=native_joint_chunk.SCHEMA or Path(labels["source_manifest"])!=a.data/"manifest.json"
            or data.doc["overview_panorama"]!=optics.document()):
        raise ValueError("Original joint labels and panoramic RGB have different provenance")
    require_hashes(labels["inputs"])
    with np.load(labels["arrays"],allow_pickle=False) as f:
        table,eligible = f["labels"],f["eligible"]
    if table.shape!=data.action.shape or eligible.shape!=(len(data.rows),) or eligible.dtype!=bool:
        raise ValueError("The actual native joint bank does not match its observation windows")
    entry = read(a.fit)["results"][TCP_AND_JOINTS]
    start = Path(entry["weights"])
    if entry.get("overview_panorama")!=optics.document():
        raise ValueError("Initialize perception from the original trained panoramic checkpoint")
    require_hashes({str(start):entry["weights_sha256"]})
    pins = fingerprints([a.data/"manifest.json",a.labels,a.fit,a.urdf,start,Path(__file__),
                         Path(native_joint_chunk.__file__),Path(native_joint_actor.__file__),Path(optics.__file__)])
    if labels["inputs"].get(str(a.urdf))!=pins[str(a.urdf)]:
        raise ValueError("Keep the same mounted arm across the new action representation")
    layout = JointLayout.from_document(data.doc["layout"])
    model = NativeJointSmolVLA(a.device,layout,a.urdf)
    model.load_cartesian_prior(start)
    pool = [weighted(data.rows,eligible,k) for k in (False,True)]
    optimizer = torch.optim.AdamW(model.actor.weights.values(),lr=a.lr)
    rng = np.random.default_rng(47036)
    torch.manual_seed(47036)
    a.output.mkdir(parents=True,exist_ok=False)
    save(a.output/"protocol.json",dict(inputs=pins,steps=a.steps,lr=a.lr,latent=native_joint_chunk.SCHEMA,
        panorama_windows=len(pool[1][0]),scope="Actual six-joint labels. Outputs remain a TCP/jaw chunk; native path certificate is checked independently."))
    for step in range(1,a.steps+1):
        idx = np.concatenate([rng.choice(ids,size=2,p=prob) for ids,prob in pool])
        x,state,task,_ = panorama_inputs(data,idx)
        model.policy.train()
        optimizer.zero_grad(set_to_none=True)
        loss = model.flow_loss(x,state,task,table[idx])
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("The native joint flow produced nonfinite gradients")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.actor.weights.values(),5.,error_if_nonfinite=True)
        optimizer.step()
        if step%10==0 or step==1:
            print(json.dumps(dict(step=step,train_loss=float(loss.detach()))),flush=True)
    weights = a.output/"native_joint_flow_to_tcp.safetensors"
    model.checkpoint(weights)
    model.restore(weights)
    model.policy.eval()
    validation = np.asarray([i for i,r in enumerate(data.rows) if r["split"]=="validation" and eligible[i]])
    validation = validation[np.linspace(0,len(validation)-1,min(128,len(validation)),dtype=int)]
    errors,contracted = [],[]
    with torch.no_grad():
        for i in range(0,len(validation),4):
            x,s,p,label = panorama_inputs(data,validation[i:i+4])
            predicted = model.predict_native(x,s,p,generator=torch.Generator().manual_seed(47037+i))
            for (chunk,_,scaled),truth in zip(predicted,label,strict=True):
                errors.append(float(np.linalg.norm((chunk[:4,:3]-truth[:4,:3]).sum(axis=0))*1000.))
                contracted.append(scaled)
    require_hashes(pins)
    result = dict(input_contract=model.input_contract,weights=str(weights),weights_sha256=sha256(weights),
        wide_action_updates=a.steps,trained_wide_hfov_rad=optics.WIDE_FOV,overview_panorama=optics.document(),
        real_panorama_updates=a.steps,real_panorama_windows=len(pool[1][0]),
        native_latent=native_joint_chunk.SCHEMA,mounted_urdf_sha256=sha256(a.urdf))
    save(a.output/"fit.json",dict(results={TCP_AND_JOINTS:result}))
    summary = dict(n=len(errors),legacy_center_projected_prefix_mm=float(np.mean(errors)),
        within_action_envelope=len(errors),steps_contracted=int(sum(contracted)),
        scope="Offline diagnostic. No physical collision, grip or tray claims.")
    save(a.output/"comparison.json",summary)
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","labels","fit","urdf","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--lr",type=float,default=4.e-5)
    p.add_argument("--steps",type=int,default=1800)
    a = p.parse_args()
    if a.lr<=0. or a.steps<1:
        p.error("Expected a positive native training schedule")
    torch.set_num_threads(2)
    train(a)
