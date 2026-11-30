"""Compare native VLA approach and closure against untouched measured observations."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from .continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_GAP_M
from .continuous_joint_observation import JointLayout, TCP_AND_JOINTS
from .fit_continuous_launch_balance import PROMPT
from .grounded_native_joint_actor import GroundedNativeJointVLA
from .native_joint_actor import NativeJointSmolVLA
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


def compare(predicted, target, packet):
    p, q = predicted[:EXECUTE_STEPS], target[:EXECUTE_STEPS]
    step, expected = p[:, :3].sum(axis=0), q[:, :3].sum(axis=0)
    jaw_min = float(p[:, 6].min())
    length = np.linalg.norm(expected)
    return dict(endpoint_mm=float(np.linalg.norm(step-expected)*1000), min_jaw_mm=jaw_min*1000,
                jaw_mae_mm=float(np.abs(p[:, 6]-q[:, 6]).mean()*1000),
                positive_progress=bool(np.dot(step, expected)>0.) if length>.004 else None,
                clear_close=bool(jaw_min<.75*MAX_GAP_M and packet[7]-jaw_min>.0015))


@torch.inference_mode()
def evaluate(actor, entries, images, packets, targets, mode):
    scores = []
    for i in range(0, len(entries), 4):
        j = min(i+4, len(entries))
        for run in range(2):
            generator = torch.Generator().manual_seed(48381+i*2+run)
            opts = {} if mode=="native" else {"enabled":mode=="image_adapter"}
            forecast = actor.predict_native(images[i:j], packets[i:j], [PROMPT]*(j-i), generator=generator, **opts)
            for (control, *_), recorded, packet, row in zip(forecast, targets[i:j], packets[i:j], entries[i:j], strict=True):
                scores.append(row | {"sample":run} | compare(control, recorded, packet))
    return scores


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["site"],row["stage"])].append(row)
        grouped[("all",row["stage"])].append(row)
    output = []
    for (site,stage), obs in sorted(grouped.items()):
        progress = [r["positive_progress"] for r in obs if r["positive_progress"] is not None]
        output.append(dict(site=site,stage=stage,predictions=len(obs),
            endpoint_mm=float(np.mean([r["endpoint_mm"] for r in obs])),
            jaw_mae_mm=float(np.mean([r["jaw_mae_mm"] for r in obs])),
            positive_progress=sum(progress),measurable_progress=len(progress),
            clear_close=sum(r["clear_close"] for r in obs)))
    return output


def run(a):
    metadata = a.data/"dataset.json"
    doc = read(metadata)
    if doc["schema"]!="held-measured-panorama-approach-only-v1" or len(doc["trees"])<3:
        raise ValueError("Require original independently witnessed approach-only evidence")
    rows = doc["rows"]
    manifest = read(a.training)
    if {r["tree"] for r in manifest["rows"] if r["split"]=="train"}.intersection(doc["trees"]):
        raise ValueError("No evaluation tree can be used for training")
    fits = [read(path)["results"][TCP_AND_JOINTS] for path in (a.native, a.grounded)]
    pins = doc["inputs"] | fingerprints([metadata, a.training, a.native, a.grounded, Path(__file__)])
    if str(a.training) not in doc["inputs"]:
        raise ValueError("The original registered split changed")
    pins |= {f["weights"]:f["weights_sha256"] for f in fits}
    pins[str(a.urdf)] = fits[0]["mounted_urdf_sha256"]
    if fits[1]["mounted_urdf_sha256"]!=fits[0]["mounted_urdf_sha256"]:
        raise ValueError("Both policies require the exact same mounted arm")
    require_hashes(pins)
    tape = a.data/"observed_prefixes.npz"
    if str(tape) not in pins:
        raise ValueError("Unsigned held RGB and joint feedback")
    with np.load(tape, allow_pickle=False) as raw:
        rgb, packets, targets = [raw[k] for k in ("views","state","actions")]
    n = len(rows)
    if (rgb.shape!=(n,2,3,256,256) or rgb.dtype!=np.uint8 or packets.shape!=(n,14)
            or targets.shape!=(n,HORIZON,7) or not np.isfinite(packets).all() or not np.isfinite(targets).all()):
        raise ValueError("Invalid synchronized held observations")
    layout = JointLayout.from_document(manifest["layout"])
    samples = {}
    for kind, fit, modes in ((NativeJointSmolVLA,fits[0],("native",)),
                             (GroundedNativeJointVLA,fits[1],("image_adapter","adapter_disabled"))):
        actor = kind(a.device,layout,a.urdf)
        actor.restore(Path(fit["weights"]))
        actor.policy.eval()
        for mode in modes:
            samples[mode] = evaluate(actor, rows, rgb, packets, targets, mode)
            print(json.dumps({mode:[r for r in summarize(samples[mode]) if r["site"]=="all"]}),flush=True)
        del actor
    require_hashes(pins)
    save(a.out,dict(summary={k:summarize(v) for k,v in samples.items()},predictions=samples,inputs=pins,
                    scope="Open-loop replay of original RGB and measured proprioception. No physical success is inferred."))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "training", "native", "grounded", "urdf", "out"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    torch.set_num_threads(2)
    run(p.parse_args())
