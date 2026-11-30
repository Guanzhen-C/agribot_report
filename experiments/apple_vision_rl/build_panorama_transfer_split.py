"""Hold out the panorama review trees before training a local RGB feature."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .fit_continuous_rgb_grounding import prepare
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


def run(a):
    old, pan, bodies, route = map(read,(a.narrow,a.panorama,a.instances,a.route))
    validation = {r["tree"] for r in pan["rows"] if r["role"]!="train"}
    validation |= {r["tree"] for r in bodies["rows"] if r["role"]!="train"}
    final = {r["tree"] for r in route["evidence"]}
    if (old["schema"]!="original-orchard-rgb-body-supervision-v1" or len(final)!=3 or len(validation)<5):
        raise ValueError("Require original RGB labels, independent optical checks and the three frozen route trees")
    forbidden = validation|final
    archive = a.narrow.parent/"frames.npz"
    pins = fingerprints([a.narrow,a.panorama,a.instances,a.route,archive,Path(__file__)])
    if old["inputs"].get(str(archive))!=pins[str(archive)]:
        raise ValueError("The old camera archive must match its signed original source")
    for source in (old,pan,bodies,route):
        sig = source["inputs"]
        if any(pins[k]!=sig[k] for k in pins.keys()&sig.keys()):
            raise ValueError("Different evidence reported for the same orchard asset")
        pins |= sig
    require_hashes(pins)
    rows = old["rows"]
    keep = np.array([r["tree"] not in forbidden for r in rows],dtype=bool)
    with np.load(archive,allow_pickle=False) as f:
        if list(f["role"])!=[r["role"] for r in rows] or list(f["tree"])!=[r["tree"] for r in rows]:
            raise ValueError("Camera arrays cannot be reassigned to arbitrary orchard trees")
        x = {k:f[k][keep] for k in ("views","pixels","tree","role")}
    _,_,role,trees,camera,_ = prepare(x)
    if len(set(trees[role=="test"]))<12 or min(Counter(zip(role,camera)).values())<4 or len(set(zip(role,camera)))!=6:
        raise ValueError("The original narrow-camera validation must remain broad after excluding the new checks")
    retained = [r for r,include in zip(rows,keep,strict=True) if include]
    counts = {}
    for label in ("train","validation","test"):
        select = role==label
        counts[label] = dict(frames=sum(r["role"]==label for r in retained),trees=len(set(trees[select])),
                            wrist=int((select&(camera==0)).sum()),overview=int((select&(camera==1)).sum()))
    a.output.mkdir(parents=True,exist_ok=False)
    out = a.output/"frames.npz"
    np.savez_compressed(out,**x)
    save(a.output/"dataset.json",dict(schema=old["schema"],rows=retained,counts=counts,
        withheld_trees=sorted({int(t) for t in trees[role=="test"]}), excluded_review_trees=sorted(forbidden),
        route_holdout=sorted(final),inputs=pins|fingerprints([out]),
        scope="Unchanged actual RGB pixels. Panorama review trees and all final-route trees excluded from every fit/selection role."))
    print(json.dumps(dict(counts=counts, holdout=sorted(forbidden))),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("narrow","panorama","instances","route","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    run(p.parse_args())
