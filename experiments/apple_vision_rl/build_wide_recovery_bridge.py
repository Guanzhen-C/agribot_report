"""Append wide-camera physical recovery windows without changing held evaluations."""

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil

import numpy as np

from .build_orchard_correction_corpus import clips
from .build_wide_orchard_bridge import lens_checked
from .continuous_dataset import sha256
from .continuous_joint_observation import JointLayout, recorded_state
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


def append(a):
    manifest = a.baseline/"manifest.json"
    doc = read(manifest)
    require_hashes({str(a.baseline/p):h for p,h in doc["bundles"].items()})
    inventory = {r["site"]:r["tree"] for r in read(a.inventory)["rows"]}
    registry = read(a.registry)
    accepted = {r["tree"] for r in doc["rows"] if r["split"]=="train"}
    withheld = {r["tree"] for r in doc["rows"] if r["split"]!="train"}
    layout = JointLayout.from_document(doc["layout"])
    if accepted & withheld:
        raise ValueError("The portable cohort was not partitioned by tree")
    pins = fingerprints([a.registry,a.inventory,manifest,Path(__file__),
                         a.baseline/"wide_admission.json"])
    known = {(r["tape"],r["time_ns"]) for r in doc["rows"]}
    admissions, windows = [], []
    for proof in a.correction:
        lens = lens_checked(proof.parent)
        rows, witnesses, signatures = clips(proof,inventory,registry)
        pins |= signatures | fingerprints([lens])
        admissions.extend(witnesses)
        for site,tree,_,samples,scope in rows:
            if tree not in accepted or tree in withheld or scope!="correction_only":
                raise ValueError("Recoveries must stay in their original training split")
            for window,stage in samples:
                tape = str(window.tracks[0].parent)
                key = tape,window.stamp_ns
                if key in known:
                    raise ValueError("A recovery window is already present")
                try:
                    feedback = recorded_state(window)
                    layout.normalize(feedback[8:])
                except (ValueError,KeyError):
                    continue
                known.add(key)
                windows.append((dict(site=site,tree=tree,split="train",scope="wide_recovery_only",
                     stage=stage,tape=tape,time_ns=key[1]),feedback,window.actions,window.tracks))
    trees = {r["tree"] for r,*_ in windows}
    if len(trees)<2 or len(windows)<50:
        raise ValueError(f"Need verified data from at least two training trees; have {len(trees)} / {len(windows)}")
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    offsets = []
    bank = a.output/"camera_jpeg.bin"
    with bank.open("xb") as dest, (a.baseline/"camera_jpeg.bin").open("rb") as src:
        shutil.copyfileobj(src,dest)
        for _,_,_,images in windows:
            offsets.append([])
            for image in images:
                blob = image.read_bytes()
                offsets[-1].append([dest.tell(),len(blob)])
                dest.write(blob)
    tape = a.output/"actions.npz"
    with np.load(a.baseline/"actions.npz",allow_pickle=False) as base:
        np.savez_compressed(tape,state=np.concatenate([base["state"],[q for _,q,_,_ in windows]]),
            actions=np.concatenate([base["actions"],np.asarray([u for _,_,u,_ in windows],dtype=np.float32)]),
            offsets=np.concatenate([base["offsets"],np.asarray(offsets,dtype=np.int64)]))
    all_rows = doc["rows"]+[r for r,*_ in windows]
    train = [r for r in all_rows if r["split"]=="train"]
    counts = doc["counts"] | {"train":dict(windows=len(train),trees=len({r["tree"] for r in train}),
        recordings=len({r["tape"] for r in train}),stages=dict(Counter(r["stage"] for r in train)))}
    save(a.output/"manifest.json",doc|dict(rows=all_rows,counts=counts,
         bundles={p.name:sha256(p) for p in (bank,tape)}))
    save(a.output/"recovery_admission.json",dict(inputs=pins,original_manifest_sha256=sha256(manifest),
         windows=len(windows),trees=sorted(trees),recordings=admissions,
         scope="Physically executed recoveries only; no fruit targets in the exported model data."))
    print(json.dumps(dict(wide_recovery_windows=len(windows),trees=sorted(trees),train=len(train))),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda s:Path(s).resolve()
    for key in ("baseline","registry","inventory","output"):
        p.add_argument("--"+key,type=path,required=True)
    p.add_argument("--correction",type=path,action="append",required=True)
    append(p.parse_args())
