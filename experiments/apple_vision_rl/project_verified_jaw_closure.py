"""Recover the original total jaw action from physically witnessed four-camera closures."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .build_native_joint_labels import valid_fk
from .build_orchard_panorama import joined
from .continuous_chunk import (EXECUTE_STEPS,HORIZON,MAX_CMD_AGE_NS,MAX_GAP_M,
                               MAX_JOINT_AGE_NS,PERIOD_NS,relative_actions)
from .continuous_dataset import age_allowed
from .continuous_joint_observation import index_frames
from .native_joint_chunk import NativeChunk,SCHEMA
from .orchard_overview_panorama import SCOPE
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save


MAX_ASYMMETRY_M = .0005


def strong_closing(start, targets):
    reduced = np.min(targets[:EXECUTE_STEPS])
    return start>=.72*MAX_GAP_M and reduced<.75*MAX_GAP_M and start-reduced>.0015


def symmetric_closure(commands,start):
    if (commands.shape!=(HORIZON,8) or not np.isfinite(commands).all() or
            np.any((commands[:,6:]<-1.e-7)|(commands[:,6:]>MAX_GAP_M/2.+1.e-7))):
        raise ValueError("Invalid stock motor commands")
    fingers = commands[:,6:]
    gap = fingers.sum(axis=1)
    if (np.max(np.abs(fingers[:,0]-fingers[:,1]))>MAX_ASYMMETRY_M or
            np.any(np.diff(fingers,axis=0)>1.e-7) or not strong_closing(start,gap)):
        raise ValueError("No small-asymmetry, monotonic and substantial closure")
    projected = commands.copy()
    projected[:,6:] = .5*gap[:,None]
    if not np.array_equal(projected[:,6:].sum(axis=1),gap):
        raise ValueError("The total observed jaw action must not change")
    return projected


def physical_witness(folder,registered):
    tape = Path(registered["recording"])
    proof = Path(registered["proof"])
    doc = read(proof)
    name,tree = registered["site"],registered["tree"]
    if registered.get("physical_scope","complete")=="pretransfer_only":
        if doc["schema"]!="actual-orchard-incomplete-pick-stage-supervision-v1":
            raise ValueError("Partial supervision must certify only pre-transfer motion")
        case, = (r for r in doc["cases"] if r["site"]==name and r["tree"]==tree and r["tape"]==str(tape))
        if case["successful_pick"] or case["complete_route"]:
            raise ValueError("A partial recording cannot claim complete custody")
        close_times,reviewed = frozenset(case["windows"]["close"]),doc["inputs"]
    else:
        if (doc["schema"]!="original-orchard-independent-stow-to-box-v1" or doc["complete_route"] or
                (doc["site"],doc["tree"],Path(doc["episode"]))!=(name,tree,tape)):
            raise ValueError("The closure must come from the same signed original orchard trial")
        close_times,reviewed = None,doc["signed"]
    if folder!=tape.parents[1]:
        raise ValueError("The optical source is not from the physical trial")
    files = [tape/name for name in ("samples.jsonl","side_lenses.jsonl")]
    trace = folder/"stem_trace.jsonl"
    if str(trace) not in reviewed or str(files[0]) not in reviewed:
        raise ValueError("Only signed native contact and servo data may supervise closure")
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    grip, = (r for r in events if r["event"]=="established_grip" and not r["stem_broken"])
    detach, = (r for r in events if r["event"]=="break" and r["fruit"]==grip["fruit"])
    if not (detach["left"] and detach["right"] and grip["sim_s"]<detach["sim_s"]):
        raise ValueError("Require the same real opposed stem hold then break")
    return *map(index_frames,files),round(grip["sim_s"]*1.e9),close_times,reviewed,proof


def project(a):
    manifest = a.data/"manifest.json"
    doc,native,admitted = map(read,(manifest,a.labels,a.admission))
    if native["schema"]!=SCHEMA or Path(native["source_manifest"])!=manifest:
        raise ValueError("Require the exact signed native action bank bound to this data")
    held = {row["tree"] for row in doc["rows"] if row["split"]!="train"}
    evidence = {r["recording"]:r for r in admitted["recordings"]
                if r.get("physical_scope","complete") in ("complete","pretransfer_only")}
    pins = native["inputs"] | admitted["inputs"] | fingerprints([manifest,a.labels,a.admission,Path(__file__)])
    pins.update({str(a.data/name):sha for name,sha in doc["bundles"].items()})
    pins.update(fingerprints([a.urdf]))
    if pins[str(a.urdf)]!=native["inputs"].get(str(a.urdf)):
        raise ValueError("The mounted geometry must match the original native label certificate")
    require_hashes(pins)
    with np.load(native["arrays"],allow_pickle=False) as f:
        labels,valid = f["labels"],f["eligible"]
    with np.load(a.data/"actions.npz",allow_pickle=False) as f:
        measured,tcp_actions = f["state"],f["actions"]
    arm = NativeChunk(a.urdf)
    witnessed,recovered,rejected = {},[],Counter()
    for i,row in enumerate(doc["rows"]):
        if (valid[i] or row["split"]!="train" or row["scope"]!=SCOPE or row["stage"]!="close"
                or not strong_closing(measured[i,7],tcp_actions[i,:,6])):
            continue
        tape,stamp = Path(row["tape"]),row["time_ns"]
        record = evidence.get(str(tape))
        if record is None or row["tree"] in held or (record["site"],record["tree"])!=(row["site"],row["tree"]):
            raise ValueError("No unregistered or held tree may contribute labels")
        if tape not in witnessed:
            witnessed[tape] = physical_witness(tape.parents[1],record)
        samples,sides,grip,preregistered,signed,proof = witnessed[tape]
        original = samples[stamp]
        if stamp+EXECUTE_STEPS*PERIOD_NS>=grip or (preregistered is not None and stamp not in preregistered):
            rejected["not within proven pre-contact closure"] += 1
            continue
        pictures = joined(original,sides[stamp],stamp)
        if pictures is None or any(str(tape/key) not in pins for key in
                                   (original["wrist"],original["overview"],*pictures.values())):
            raise ValueError("The four synchronized original image files must remain signed")
        q = np.asarray(original["measured_joints"],dtype=np.float64)
        if (q.shape!=(8,) or not age_allowed(original,"feedback_ns",MAX_JOINT_AGE_NS) or
                not np.allclose(np.r_[original["measured"],q[:6]],measured[i],atol=1.e-7,rtol=0.) or
                abs(q[6:].sum()-measured[i,7])>1.e-7 or not valid_fk(arm.arm,q[:6],measured[i,:8])):
            raise ValueError("Cannot pair the image with a different measured arm state")
        future = [samples[stamp+j*PERIOD_NS] for j in range(1,HORIZON+1)]
        commands,targets = [np.asarray([r[k] for r in future]) for k in ("command_joints","target")]
        if (commands.shape!=(HORIZON,8) or any(not age_allowed(r,"command_ns",MAX_CMD_AGE_NS) for r in future) or
                not np.allclose(relative_actions(measured[i,:8],targets),tcp_actions[i],atol=1.e-7,rtol=0.) or
                any(abs(u[6:].sum()-p[7])>1.e-7 or not valid_fk(arm.arm,u[:6],p)
                    for u,p in zip(commands,targets,strict=True))):
            raise ValueError("The recorded six-joint targets and total gap do not match this action")
        try:
            labels[i] = arm.encode(q[:6],symmetric_closure(commands,measured[i,7]))
        except ValueError as error:
            rejected[str(error)] += 1
            continue
        valid[i] = True
        pins |= signed | fingerprints([proof])
        recovered.append(dict(index=i,site=row["site"],tree=row["tree"],recording=str(tape),
            time_ns=stamp,grip_ns=grip,peak_asymmetry_m=float(np.abs(commands[:,6]-commands[:,7]).max())))
    if len(recovered)<10 or len({r["tree"] for r in recovered})<3:
        raise ValueError(f"Require enough physically recertified closed-jaw supervision: {len(recovered)}, {rejected}")
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    arrays = a.output/"native_joint_chunks.npz"
    np.savez_compressed(arrays,labels=labels,eligible=valid)
    counts = Counter(row["split"] for row,keep in zip(doc["rows"],valid,strict=True) if keep)
    save(a.output/"native_labels.json",native|dict(arrays=str(arrays),counts=dict(counts),
        true_panorama_windows=native["true_panorama_windows"]+len(recovered),inputs=pins|fingerprints([arrays]),
        jaw_closure_projection=dict(recorded_windows=recovered,rejected=dict(rejected)),
        scope="Training only: unchanged six native motor commands and exact total jaw action before observed grip. "
              "Per-finger asymmetry is not a modeled action."))
    print(json.dumps(dict(recovered=len(recovered),trees=len({r["tree"] for r in recovered}),rejected=rejected)),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data","labels","admission","urdf","output"):
        parser.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    project(parser.parse_args())
