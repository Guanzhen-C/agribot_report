"""Join the images to original six-joint servo commands, not to inverse-generated labels."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import native_joint_chunk as geometry
from .continuous_chunk import HORIZON, MAX_CMD_AGE_NS, MAX_JOINT_AGE_NS, PERIOD_NS, relative_actions
from .continuous_dataset import age_allowed
from .continuous_joint_observation import JointLayout, index_frames
from .native_joint_chunk import NativeChunk, SCHEMA
from .orchard_overview_panorama import SCOPE
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read,save


def valid_fk(arm,q,real):
    p,r = arm.pose(q)
    return np.linalg.norm(p-real[:3])<=1.e-6 and (r*Rotation.from_quat(real[3:7]).inv()).magnitude()<=1.e-5


def build(a):
    manifest = a.data/"manifest.json"
    doc = read(manifest)
    require_hashes({str(a.data/p):h for p,h in doc["bundles"].items()})
    native = NativeChunk(a.urdf)
    if JointLayout.from_urdf(a.urdf)!=JointLayout.from_document(doc["layout"]):
        raise ValueError("The real recorded Lite6 input layout changed")
    with np.load(a.data/"actions.npz",allow_pickle=False) as arrays:
        states,targets = arrays["state"],arrays["actions"]
    bank = np.zeros_like(targets,dtype=np.float32)
    enrolled = np.zeros(len(states),dtype=bool)
    groups = defaultdict(list)
    for i,r in enumerate(doc["rows"]):
        groups[Path(r["tape"])].append(i)
    rejected = Counter()
    pins = fingerprints([a.urdf,manifest,a.data/"actions.npz",Path(__file__),
                         Path(geometry.__file__)])
    for tape,inds in sorted(groups.items()):
        raw = tape/"samples.jsonl"
        rows = index_frames(raw)
        checked_target = {}
        pins |= fingerprints([raw])
        for i in inds:
            t = doc["rows"][i]["time_ns"]
            source = rows[t]
            feedback = np.asarray(source["measured_joints"])
            if (not age_allowed(source,"feedback_ns",MAX_JOINT_AGE_NS) or feedback.shape!=(8,) or
                    not np.allclose(np.r_[source["measured"],feedback[:6]],states[i],atol=1.e-7,rtol=0.) or
                    abs(feedback[6:].sum()-states[i,7])>1.e-7 or not valid_fk(native.arm,feedback[:6],states[i,:8])):
                raise ValueError(f"Actual source feedback does not match portable RGB/state time {t}: {tape}")
            seq = [rows[t+j*PERIOD_NS] for j in range(1,HORIZON+1)]
            future = np.asarray([r["target"] for r in seq])
            if not np.allclose(relative_actions(states[i,:8],future),targets[i],atol=1.e-7,rtol=0.):
                raise ValueError("The archived Cartesian trajectories are not those from the original joint commands")
            for row in seq:
                stamp = row["t_ns"]
                if stamp not in checked_target:
                    q = np.asarray(row["command_joints"],dtype=np.float64)
                    pose = row["target"]
                    if (not age_allowed(row,"command_ns",MAX_CMD_AGE_NS) or q.shape!=(8,) or
                            abs(q[6:].sum()-pose[7])>1.e-7 or not valid_fk(native.arm,q[:6],pose)):
                        raise ValueError("The original command or mounted geometry changed")
                    checked_target[stamp] = q
            try:
                bank[i] = native.encode(feedback[:6],[checked_target[r["t_ns"]] for r in seq])
            except ValueError:
                rejected[(doc["rows"][i]["split"],doc["rows"][i]["stage"])] += 1
            else:
                enrolled[i] = True
    counts = Counter(row["split"] for row,keep in zip(doc["rows"],enrolled,strict=True) if keep)
    pano = [r for r,keep in zip(doc["rows"],enrolled,strict=True) if keep and r["scope"]==SCOPE]
    if (counts["train"]<3000 or counts["validation"]<100 or len(pano)<240 or
            len({r["tree"] for r in pano})<3 or any(r["split"]!="train" for r in pano)):
        raise ValueError(f"Insufficient original observations remaining after validation: {counts}; panorama={len(pano)}")
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    file = a.output/"native_joint_chunks.npz"
    np.savez_compressed(file,labels=bank,eligible=enrolled)
    save(a.output/"native_labels.json",dict(schema=SCHEMA,arrays=str(file),source_manifest=str(manifest),
         counts=dict(counts),true_panorama_windows=len(pano),inputs=pins|fingerprints([file]),
         refused={f"{split}/{stage}":n for (split,stage),n in sorted(rejected.items())},
         scope="Exact physical command joints and measured observations; no Cartesian inverse solution or fruit target labels."))
    print(json.dumps(dict(counts=counts,panorama=len(pano),refused=sum(rejected.values()))),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","urdf","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    build(p.parse_args())
