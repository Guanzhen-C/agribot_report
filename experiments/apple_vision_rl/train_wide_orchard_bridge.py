"""Adapt the same native action model using calibrated and physically captured wide views."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from . import fit_continuous_contact_balance as contact
from .build_wide_orchard_bridge import WIDE_FOV, WIDE_PREFIX
from .continuous_dataset import sha256
from .continuous_joint_actor import JointStateSmolVLA
from .continuous_joint_observation import TCP_AND_JOINTS, JointLayout
from .fit_continuous_stem_custody import directed_losses
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save
from .train_coordinate_free_orchard import Portable

STOCK_FOV = 1.25
SEED = 44317


def stock_to_wide(overview):
    """Map only original rays into the broader canvas; the unobserved region is black."""
    if overview.shape!=(3,256,256) or overview.dtype!=np.uint8:
        raise ValueError("Expected the native overview letterbox")
    scale = math.tan(STOCK_FOV/2.) / math.tan(WIDE_FOV/2.)
    ray_region = Image.fromarray(np.ascontiguousarray(overview[:,32:224].transpose(1,2,0)))
    x,y = round(scale*256),round(scale*192)
    image = np.zeros_like(overview)
    region = np.asarray(ray_region.resize((x,y),Image.Resampling.LANCZOS)).transpose(2,0,1)
    left,top = (256-x)//2,(256-y)//2
    image[:,top:top+y,left:left+x] = region
    return image


def measures(data, ids):
    images,state,language,action = data.batch(ids)
    for row,i in enumerate(ids):
        if not data.rows[i]["scope"].startswith(WIDE_PREFIX):
            images[row,1] = stock_to_wide(images[row,1])
    return images,state,language,action


def training_pool(data, wide):
    ids = np.array([i for i,r in enumerate(data.rows) if r["split"]=="train"
                   and r["scope"].startswith(WIDE_PREFIX)==wide])
    if len(ids)<20:
        raise ValueError("Require actual data on both sides of the calibration bridge")
    stages, trees = (Counter(data.rows[i][key] for i in ids) for key in ("stage","tree"))
    weights = np.array([(2. if data.rows[i]["stage"] in ("launch","approach","curved_approach") else 1.)
        / math.sqrt(stages[data.rows[i]["stage"]]*trees[data.rows[i]["tree"]]) for i in ids])
    return ids,weights/weights.sum()


def fit(a):
    data = Portable(a.data,checked=True)
    lens = data.doc["research_wide_hfov_rad"]
    if not math.isclose(lens,WIDE_FOV,rel_tol=0.,abs_tol=1.e-8) or any(
            r["split"]!="train" and r["scope"].startswith(WIDE_PREFIX) for r in data.rows):
        raise ValueError("Wide-camera training and original held scenes must remain isolated")
    chosen = read(a.fit)["results"][TCP_AND_JOINTS]
    base = Path(chosen["weights"])
    require_hashes({str(base):chosen["weights_sha256"]})
    layout = JointLayout.from_document(data.doc["layout"])
    pools = [training_pool(data,wide) for wide in (False,True)]
    holdout = np.array([i for i,r in enumerate(data.rows) if r["split"]=="validation"])
    holdout = holdout[np.linspace(0,len(holdout)-1,min(len(holdout),128),dtype=int)]
    a.output.mkdir(parents=True,exist_ok=False)
    pins = fingerprints([a.data/"manifest.json",a.fit,base,Path(__file__)])
    save(a.output/"protocol.json",dict(inputs=pins,steps=a.steps,wide_windows=len(pools[1][0]),seed=SEED,
        research_wide_hfov_rad=lens,scope="Held stock rays are only a projected offline check, not a wide physical trial."))
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    actor = JointStateSmolVLA(a.device,layout,TCP_AND_JOINTS)
    actor.restore(base)
    if a.device=="cuda" and not torch.cuda.is_bf16_supported():
        actor.policy.float()
        actor.actor.autocast = lambda:torch.autocast("cuda",enabled=False)
    solver = torch.optim.AdamW(actor.actor.weights.values(),lr=a.lr)

    def validation():
        actor.policy.eval()
        errors = []
        with torch.no_grad():
            for start in range(0,len(holdout),4):
                x,s,language,y = measures(data,holdout[start:start+4])
                p = actor.predict(x,s,language,generator=torch.Generator().manual_seed(SEED+start))
                errors.extend(1000.*np.linalg.norm((p-y)[:,:4,:3].sum(axis=1),axis=1))
        return float(np.mean(errors))

    before = validation()
    print(json.dumps(dict(projected_stock_validation_before_mm=before)),flush=True)
    with patch.object(contact,"losses_on_clean",directed_losses):
        for step in range(1,a.steps+1):
            actor.policy.train()
            solver.zero_grad(set_to_none=True)
            chosen_ids = np.concatenate([rng.choice(i,size=2,p=p) for i,p in pools])
            loss = contact.constrained_flow(actor,*measures(data,chosen_ids))
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("Nonfinite native action update")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.actor.weights.values(),5.,error_if_nonfinite=True)
            solver.step()
            print(json.dumps(dict(step=step,train_loss=float(loss.detach()))),flush=True)
    output = (a.output/"wide_camera_native_flow.safetensors").resolve()
    actor.checkpoint(output)
    actor.restore(output)
    after = validation()
    entry = dict(weights=str(output),weights_sha256=sha256(output),input_contract=actor.input_contract,
                 trained_wide_hfov_rad=lens,wide_action_updates=a.steps)
    require_hashes(pins)
    save(a.output/"fit.json",dict(results={TCP_AND_JOINTS:entry}))
    save(a.output/"comparison.json",dict(projected_stock_before_mm=before,projected_stock_after_mm=after,
        lens_degrees=math.degrees(lens),scope="Offline diagnostic only. Requires real held pickup validation."))
    print(json.dumps(dict(site="no_site_offline",projected_stock_validation_after_mm=after)),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data","fit","output"):
        parser.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    parser.add_argument("--steps",type=int,default=1000)
    parser.add_argument("--lr",type=float,default=3.e-5)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args = parser.parse_args()
    if min(args.steps,args.lr)<=0:
        parser.error("A positive adaptation schedule is required")
    fit(args)
