"""Freeze a larger image-only wrist evaluation without touching the VLA tree split."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from .build_projected_contact_views import SCHEMA
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


def draw(trees, n):
    ordered = sorted(set(trees),key=lambda t: hashlib.sha256(f"orchard-wrist-contact-reserve-v1:{t}".encode()).digest())
    return set(ordered[:n])


def run(original, output, trees):
    manifest, archive = original/"dataset.json",original/"frames.npz"
    data = read(manifest)
    if data["schema"] != SCHEMA or str(archive) not in data["inputs"]:
        raise ValueError("Expected the hash-registered physically measured camera dataset")
    require_hashes(data["inputs"])
    with np.load(archive,allow_pickle=False) as source:
        frames,pixels,tree,role = (source[k] for k in ("views","pixels","tree","role"))
    use = (pixels[:,0]>=0).all(axis=1)
    extra = draw(tree[use & (role=="train")],trees)
    revised = role.copy()
    revised[np.isin(tree,list(extra))] = "test"
    if (len(extra)!=trees or len(set(tree[use & (revised=="train")]))<10
            or not all(set(tree[revised==a]).isdisjoint(tree[revised==b]) for a,b in (
                ("train","validation"),("train","test"),("validation","test")))):
        raise ValueError("Not enough disjoint camera trees to re-register this experiment")
    kept = pixels[use].copy()
    kept[:,1] = -1.
    output.mkdir(parents=True,exist_ok=False)
    result = output/"frames.npz"
    np.savez_compressed(result,views=frames[use],pixels=kept,tree=tree[use],role=revised[use])
    counts = {s:dict(frames=int(np.sum(revised[use]==s)),trees=len(set(tree[use & (revised==s)])))
              for s in ("train","validation","test")}
    save(output/"dataset.json",dict(schema=SCHEMA,counts=counts,additional_image_only_test_trees=sorted(map(int,extra)),
        by_tree={s:dict(Counter(map(int,tree[use & (revised==s)]))) for s in counts},
        inputs=data["inputs"]|fingerprints([manifest,result,Path(__file__)]),
        scope="Fresh auxiliary wrist encoder split only; the original VLA train and navigation holdout are not changed."))
    print(json.dumps(dict(counts=counts,extra_test_trees=sorted(map(int,extra))),allow_nan=False),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for f in ("original","output"):
        p.add_argument("--"+f,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--trees",type=int,choices=range(4,9),default=6)
    a = p.parse_args()
    run(a.original,a.output,a.trees)
