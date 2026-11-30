"""Offline factorial interchange of real views and proprioception; never sends motion."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_oblique_evidence import verify_scores
from .orchard_oblique_views import VOTE_MARGIN
from .orchard_pregrasp_scores import evaluate, extract


def crossed(wrist, overview, joint_feedback):
    return joint_feedback | {k:wrist[k] for k in ("wrist_rgb","wrist_depth_m","wrist_rgb_ns","depth_ns")} | {
        k:overview[k] for k in ("overview_rgb","overview_ns")}


def study(bank, output):
    from vla_wire import connect_vla
    from task_vla_wire import Action

    source = read(bank)
    signed = source["inputs"]|fingerprints([bank,Path(__file__)])
    require_hashes(signed)
    cfg = read(Path(source["config"]))
    row, = [r for r in source["rows"] if r["fold"]=="diagnostic" and r["outcomes"].get("aimed_plus")
            and not r["outcomes"].get("oblique_plus")]
    original = read(Path(row["record"]))
    choices = ("oblique_plus","aimed_plus")
    raw = []
    for name in choices:
        view = original["choices"][name]
        frames = [extract(x,view["goal"],original,signed) for x in view["views"]]
        for v, f in zip(view["votes"],frames,strict=True):
            verify_scores(f,v)
        raw.append(frames)
    scores = []
    with connect_vla(Path(cfg["adapter"]),output.with_suffix(".model.log"),whole_task=True) as policy:
        if (policy.metadata["adapter_sha256"]!=signed[cfg["adapter"]] or
                policy.metadata["min_margin"]!=VOTE_MARGIN):
            raise ValueError("A different native model would invalidate the modality contrast")
        for w,o,j in product(range(2),repeat=3):
            votes = []
            for sample in range(2):
                result = evaluate(policy,crossed(raw[w][sample],raw[o][sample],raw[j][sample]))
                if w==o==j:
                    orig = original["choices"][choices[w]]["votes"][sample]
                    if (result["action"]!=orig["action"] or
                            np.max(np.abs(np.subtract(result["scores"],orig["scores"])))>.02):
                        raise ValueError("The two intact measurements did not reproduce the original inference")
                signed_gap = result["scores"][Action.ADVANCE]-result["scores"][Action.CLOSE]
                votes.append(result|dict(advance_minus_close=signed_gap))
            scores.append(dict(wrist=choices[w],overview=choices[o],proprioception=choices[j],intact=w==o==j,
                          two_advances=all(v["action"]=="ADVANCE" and v["accepted"] for v in votes),votes=votes))
    save(output,dict(schema="offline-same-translation-modality-interchange-v1",tree=row["tree"],rows=scores,
                    inputs=signed,scope="Mixed modalities are recorded tensors from different frames, not a "
                    "physical observation, valid motion decision, or evidence of broad modality causality."))
    print(json.dumps([{k:v for k,v in r.items() if k!="votes"} |
                      dict(advance_minus_close=[v["advance_minus_close"] for v in r["votes"]])
                      for r in scores]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("bank","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    study(a.bank,a.output)
