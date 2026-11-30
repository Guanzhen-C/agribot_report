"""Audit chosen center estimators on older, independently acquired native stem poses."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .adaptive_stem_views import choose_pair
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_cylindrical_center import estimate, load_fit, mapped
from .stem_transport_data import live_paths
from .stem_transport_fit import sensed


def evaluate(setup,fit,out):
    import torch

    torch.set_num_threads(2)
    first,cutoff,last = load_fit(fit)
    entries,counts,used = live_paths(setup,"test")
    used |= fingerprints([Path(__file__),fit])|read(fit)["plan"]
    rows = []
    fields = ("x","xyz","roi","tcp","base","stamp","path")
    for entry in entries:
        base = {k:entry[k] for k in ("tree","key","station")}
        if not all(k in entry["frames"] for k in ("early","middle","terminal")):
            rows.append(base|dict(status="unavailable"))
            continue
        raw = [{k:entry["frames"][phase][k] for k in fields} for phase in ("early","middle","terminal")]
        pair = mapped(raw[:2],first,cutoff)
        terminal, = mapped(raw[2:],*last)
        prior = choose_pair([sensed(q,cutoff) for q in pair],terminal)
        refined = estimate(pair,terminal,prior)
        true = float(entry["frames"]["terminal"]["truth_m"])
        rows.append(base|dict(status="paired_optical" if prior["valid"] else "original_veto",
                   original=prior,refined=refined,target_m=true,paths=[q["path"] for q in raw],
                   old_abs_mm=1000*abs(prior["offset_m"]-true) if prior["valid"] else None,
                   new_abs_mm=1000*abs(refined["offset_m"]-true) if refined["valid"] else None))
    both = [r for r in rows if r.get("new_abs_mm") is not None]
    scores = {}
    for mode in ("old","new"):
        by_tree = {t:np.mean([r[mode+"_abs_mm"] for r in both if r["tree"]==t]) for t in {r["tree"] for r in both}}
        scores[mode] = dict(tree_mean_mm=float(np.mean(list(by_tree.values()))) if by_tree else None,
                            per_tree_mm={t:float(x) for t,x in by_tree.items()})
    counts.update(Counter(r["status"] for r in rows))
    counts["both_estimators"] = len(both)
    require_hashes(used)
    save(out,dict(counts=counts,rows=rows,scores=scores,inputs=used,
         scope="Older balanced test set; actual recorded arm poses, stem truth used only for errors. "
               "Unavailable observations are retained; not a physical closure result or a V61 test."))
    print(json.dumps(dict(counts=counts,scores=scores)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus","fit","output"):
        p.add_argument("--"+name,required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    evaluate(a.corpus,a.fit,a.output)
