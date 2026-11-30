"""Admit an expanded measured optical-action cohort without reusing any native observation."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .build_native_shift_action_pairs import SCHEMA
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save


def unique(rows):
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        keys = tuple(zip(r["source_tapes"],r["source_times_ns"],strict=True))
        if len(keys)!=2 or len(set(keys))!=2:
            raise ValueError("Each contrast needs two distinct physical actuator observations")
        groups[r["tree"]].append((i,keys))
    chosen,seen = [],set()
    for tree in sorted(groups):
        for i,keys in sorted(groups[tree],key=lambda k:(-rows[k[0]]["displacement_difference_mm"], k[0])):
            if not any(k in seen for k in keys):
                chosen.append(i)
                seen.update(keys)
    return sorted(chosen)


def run(a):
    doc, earlier = map(read,(a.input,a.prior))
    if doc["schema"]!=SCHEMA or earlier["schema"]!=SCHEMA:
        raise ValueError("Use only archived positive physical same-fruit pair observations")
    src = Path(doc["arrays"])
    if str(src) not in doc["inputs"]:
        raise ValueError("The raw source images/commands must already be signed")
    evidence = doc["inputs"]
    prior = earlier["inputs"]
    if any(evidence[p]!=prior[p] for p in evidence.keys()&prior.keys()):
        raise ValueError("The independently repeated orchard does not agree on common physical measurements")
    pins = evidence|prior|fingerprints([a.input,a.prior,Path(__file__)])
    require_hashes(pins)
    pairs = doc["pairs"]
    selected = unique(pairs)
    rows = [pairs[i] for i in selected]
    counts = Counter(row["tree"] for row in rows)
    old = {row["tree"] for row in earlier["pairs"]}
    if len(counts)<3 or not old.issubset(counts) or not any(counts[t]>=3 for t in counts.keys()-old):
        raise ValueError(f"The extra original settings did not contribute an adequate new independent tree: {counts}")
    with np.load(src,allow_pickle=False) as npz:
        if any(len(npz[k])!=len(pairs) for k in ("images","state","actions")):
            raise ValueError("Observed images, native states and commands must be aligned")
        selected_arrays = {k:npz[k][selected] for k in ("images","state","actions")}
    a.output.mkdir(parents=True,exist_ok=False)
    out = a.output/"paired_actions.npz"
    np.savez_compressed(out,**selected_arrays)
    save(a.output/"dataset.json",doc|dict(pairs=rows,arrays=str(out),counts=dict(counts),
        removed_repeated=len(pairs)-len(rows),inputs=pins|fingerprints([out]),
        scope="Actual source cameras, measured joints and commands, with each original source stamp used only once."))
    print(json.dumps(dict(unique_pairs=len(rows),counts=dict(counts),refused_duplicates=len(pairs)-len(rows))),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("input","prior","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    run(p.parse_args())
