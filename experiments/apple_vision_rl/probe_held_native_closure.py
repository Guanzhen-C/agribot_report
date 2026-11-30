"""Compare closure on the same independent real observation packets and noise seeds."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .continuous_chunk import HORIZON
from .continuous_dataset import sha256
from .continuous_joint_observation import JointLayout,TCP_AND_JOINTS
from .evaluate_held_panorama_approach import compare,summarize
from .fit_continuous_launch_balance import PROMPT
from .grounded_native_joint_actor import GroundedNativeJointVLA,SCHEMA
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save


def key(row):
    return row["site"],row["tree"],row["time_ns"],row["sample"]


@torch.inference_mode()
def evaluate_close(actor,rows,rgb,states,actions):
    samples = []
    for i in range(0,len(rows),4):
        limit = min(i+4,len(rows))
        group = rows[i:limit]
        if not any(r["stage"]=="close" for r in group):
            continue
        for s in range(2):
            noise = torch.Generator().manual_seed(48381+i*2+s)
            forecasts = actor.predict_native(rgb[i:limit],states[i:limit],[PROMPT]*len(group),generator=noise)
            for k,((command,*_),row) in enumerate(zip(forecasts,group,strict=True),i):
                if row["stage"]=="close":
                    samples.append(row|dict(sample=s)|compare(command,actions[k],states[k]))
    return samples


def run(a):
    metadata,tape = a.data/"dataset.json",a.data/"observed_prefixes.npz"
    registered,reference,train = read(metadata),read(a.baseline),read(a.training)
    present = read(a.fit)["results"][TCP_AND_JOINTS]
    config = read(a.fit.parent/"protocol.json")
    if (registered["schema"]!="held-measured-panorama-approach-only-v1" or
            {r["tree"] for r in train["rows"] if r["split"]=="train"}.intersection(registered["trees"]) or
            config["inputs"].get(str(a.training))!=sha256(a.training) or
            present["mounted_urdf_sha256"]!=sha256(a.urdf) or present.get("image_only_context")!=SCHEMA):
        raise ValueError("The evaluated VLA and held physical closure split do not preserve the original model contract")
    if reference["inputs"].get(str(tape))!=registered["inputs"][str(tape)]:
        raise ValueError("The earlier model rankings used another raw held image tape")
    pins = registered["inputs"]|reference["inputs"]|config["inputs"]|{present["weights"]:present["weights_sha256"]}
    pins |= fingerprints([metadata,a.baseline,a.fit,a.fit.parent/"protocol.json",a.urdf,Path(__file__)])
    require_hashes(pins)
    with np.load(tape,allow_pickle=False) as f:
        rgb,state,actions = (f[k] for k in ("views","state","actions"))
    rows = registered["rows"]
    if (rgb.shape,state.shape,actions.shape)!=((len(rows),2,3,256,256),(len(rows),14),(len(rows),HORIZON,7)):
        raise ValueError("The original synchronized optical, measured state and target data do not align")
    actor = GroundedNativeJointVLA("cpu",JointLayout.from_document(train["layout"]),a.urdf)
    actor.restore(Path(present["weights"]))
    actor.policy.eval()
    new = evaluate_close(actor,rows,rgb,state,actions)
    baseline = [r for r in reference["predictions"]["image_adapter"] if r["stage"]=="close"]
    if len(new)<16 or sorted(map(key,new))!=sorted(map(key,baseline)):
        raise ValueError("Missing identical real frames and noise repeats for the closure comparison")
    metrics = dict(before=summarize(baseline),after=summarize(new))
    save(a.output,dict(metrics=metrics,predictions=new,inputs=pins,
         scope="Same camera and encoder packets at the demonstrated closure window. Offline only, not an autonomous grasp."))
    print(json.dumps({k:[r for r in v if r["site"]=="all"] for k,v in metrics.items()}),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data","baseline","training","fit","urdf","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    torch.set_num_threads(2)
    run(p.parse_args())
