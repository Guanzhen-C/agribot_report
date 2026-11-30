"""Measure whether signed checkpoints reopen or avoid a real held-orchard empty pinch."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import probe_held_sampled_pinch_progress as stock
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read


def enrolled(summary):
    rows = summary["frames"]
    pinches = [i for i,r in enumerate(rows) if r["aperture_mm"]<=8. and r["nearest_distance_mm"]>65.]
    if len(pinches)<4 or not pinches[0]:
        raise ValueError("Need real observed premature low aperture, not guessed negative labels")
    before = [i for i in range(pinches[0]) if rows[i]["aperture_mm"]>=14. and rows[i]["nearest_distance_mm"]>65.]
    if len(before)<4:
        raise ValueError("The same held trajectory must have an independently measured pre-pinch reference")
    def spread(ii):
        return [ii[j] for j in np.linspace(0,len(ii)-1,num=4,dtype=int)]
    selected = dict.fromkeys(spread(before),"open_before_real_empty_pinch") | dict.fromkeys(spread(pinches),"actual_empty_pinch")
    return {int(rows[k]["frame"].removeprefix("chunk_").removesuffix(".npz")):v for k,v in selected.items()}


def jaw_summary(samples,stage):
    counts = {}
    for label in sorted(set(stage.values())):
        subset = [r for r in samples if stage[r["batch"]]==label]
        first = np.asarray([r["initial"][2] for r in subset])
        ends = np.asarray([r["prefix"][-1][2] for r in subset])
        whole = np.asarray([[t[2] for t in r["prefix"]] for r in subset])
        counts[label]=dict(samples=len(subset),closes_to_8_mm=int(np.sum((whole<=.008).any(axis=1))),
                           opens_4_mm=int(np.sum(ends-first>=.004)),
                           median_aperture_change_mm=float(np.median(ends-first)*1000.))
    return counts


def run(a):
    truth = read(a.aperture)
    if truth["site"]!=read(a.alignment)["site"]:
        raise ValueError("The measured closure archive is for a different held fruit")
    require_hashes(truth["inputs"])
    stage = enrolled(truth)
    old_sample, save = stock.sample,stock.save

    def measured(actor,images,states,target,axis):
        evidence = old_sample(actor,images,states,target,axis)
        evidence["jaw_by_measured_context"] = jaw_summary(evidence["samples"],stage)
        print(json.dumps(evidence["jaw_by_measured_context"]),flush=True)
        return evidence

    def signed(path,doc):
        doc |= dict(held_context=stage,inputs=doc["inputs"]|truth["inputs"]|fingerprints([a.aperture,Path(__file__)]),
                    scope="Read-only same-rendered-images, unchanged measured state and paired noise. "
                          "Held physical aperture and where contact was absent are only for audit. No training, commands, or safety approval.")
        require_hashes(doc["inputs"])
        return save(path,doc)

    with (patch.object(stock,"BATCHES",tuple(sorted(stage))),patch.object(stock,"sample",measured),
          patch.object(stock,"save",signed)):
        stock.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("alignment","route","training","urdf","before","after","aperture","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    import torch
    torch.set_num_threads(2)
    run(p.parse_args())
