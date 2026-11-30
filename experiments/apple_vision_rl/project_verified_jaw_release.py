"""Recover the measured total jaw command from signed, independent finger release ramps."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .build_native_joint_labels import valid_fk
from .continuous_chunk import EXECUTE_STEPS,HORIZON,MAX_CMD_AGE_NS,MAX_GAP_M,PERIOD_NS,relative_actions
from .continuous_dataset import age_allowed
from .continuous_joint_observation import index_frames
from .native_joint_chunk import NativeChunk,SCHEMA
from .orchard_overview_panorama import SCOPE
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save


def symmetric_total(samples):
    if (samples.shape!=(HORIZON,8) or not np.isfinite(samples).all()
            or np.any(samples[:,6:]<-1.e-7) or np.any(samples[:,6:]>MAX_GAP_M/2.+1.e-7)):
        raise ValueError("Malformed physical servo targets")
    fingers = samples[:,6:]
    if (np.max(np.abs(fingers[:,0]-fingers[:,1]))>.001 or
            np.any(np.diff(fingers,axis=0)<-1.e-7) or np.ptp(fingers[:EXECUTE_STEPS].sum(axis=1))<=1.e-6):
        raise ValueError("Not a small-asymmetry, monotonic physical release")
    projected = samples.copy()
    projected[:,6:] = fingers.sum(axis=1)[:,None]*.5
    return projected


def run(a):
    manifest, receipt = a.data/"manifest.json", a.data/"panorama_admission.json"
    doc, admitted, native = read(manifest), read(receipt), read(a.labels)
    tapes = {r["recording"]:Path(r["proof"]) for r in admitted["recordings"]
             if r.get("physical_scope","complete")=="complete"}
    if native["schema"]!=SCHEMA or Path(native["source_manifest"])!=manifest:
        raise ValueError("Require the exact registered source of the original native action bank")
    pins = native["inputs"] | admitted["inputs"] | fingerprints([receipt,a.labels,Path(__file__),a.urdf])
    if native["inputs"].get(str(a.urdf))!=pins[str(a.urdf)]:
        raise ValueError("The mounted Lite6 geometry changed")
    require_hashes(pins)
    with np.load(native["arrays"],allow_pickle=False) as file:
        labels, valid = file["labels"], file["eligible"]
    with np.load(a.data/"actions.npz",allow_pickle=False) as file:
        observed, cartesian = file["state"], file["actions"]
    arm = NativeChunk(a.urdf)
    proofs = {}
    recovered,rejected = [],Counter()
    for i, row in enumerate(doc["rows"]):
        if valid[i] or row["scope"]!=SCOPE or row["stage"]!="open" or row["split"]!="train":
            continue
        if row.get("physical_scope","complete")!="complete" or row["tape"] not in tapes:
            raise ValueError("Never project a release from a partial or held episode")
        tape = Path(row["tape"])
        if tape not in proofs:
            path = tapes[str(tape)]
            proof = read(path)
            if (proof["schema"]!="original-orchard-independent-stow-to-box-v1"
                    or Path(proof["episode"])!=tape or proof["site"]!=row["site"] or proof["tree"]!=row["tree"]):
                raise ValueError("Release provenance must match the same physically complete tree")
            require_hashes(proof["signed"])
            pins |= proof["signed"] | fingerprints([path])
            proofs[tape] = index_frames(tape/"samples.jsonl")
        raw, stamp = proofs[tape], row["time_ns"]
        source = [raw[stamp+j*PERIOD_NS] for j in range(1,HORIZON+1)]
        commands, tcp = [np.asarray([r[k] for r in source]) for k in ("command_joints","target")]
        if (commands.shape!=(HORIZON,8) or any(not age_allowed(r,"command_ns",MAX_CMD_AGE_NS) for r in source)
                or not np.allclose(relative_actions(observed[i,:8],tcp),cartesian[i],rtol=0.,atol=1.e-7)
                or any(abs(q[6:].sum()-p[7])>1.e-7 or not valid_fk(arm.arm,q[:6],p) for q,p in zip(commands,tcp,strict=True))):
            raise ValueError("The recorded servo joints, closing gap and Cartesian target disagree")
        try:
            target = symmetric_total(commands)
            label = arm.encode(observed[i,8:],target)
        except ValueError as error:
            rejected[str(error)] += 1
            continue
        if not np.array_equal(commands[:,:6],target[:,:6]) or not np.array_equal(commands[:,6:].sum(1),target[:,6:].sum(1)):
            raise ValueError("The projection must preserve every original arm target and total jaw opening")
        labels[i],valid[i] = label,True
        recovered.append(dict(index=i,site=row["site"],tree=row["tree"],time_ns=stamp,
                max_finger_delta_m=float(np.max(np.abs(commands[:,6]-commands[:,7])))))
    if len({r["tree"] for r in recovered})<3 or len(recovered)<20:
        raise ValueError("Require genuine jaw-release transitions on at least three different original trees")
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    file = a.output/"native_joint_chunks.npz"
    np.savez_compressed(file,labels=labels,eligible=valid)
    counts = Counter(row["split"] for row,keep in zip(doc["rows"],valid,strict=True) if keep)
    save(a.output/"native_labels.json",native|dict(arrays=str(file),counts=dict(counts),
         true_panorama_windows=native["true_panorama_windows"]+len(recovered),inputs=pins|fingerprints([file]),
         jaw_release_projection=dict(recorded_windows=recovered,rejected=dict(rejected)),
         scope="Exact measured six-axis targets plus the original total jaw command. Per-finger release asymmetry is not modeled."))
    print(json.dumps(dict(recovered=len(recovered),trees=len({r["tree"] for r in recovered}),rejected=rejected)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data","labels","urdf","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    run(p.parse_args())
