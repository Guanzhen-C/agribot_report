"""Re-evaluate the fixed V99 weights on newly acquired, never-steered mobile images."""

import argparse
import base64
from collections import Counter
import json
from pathlib import Path

import numpy as np

from task_vla_wire import ANNOTATED_INSTRUCTION, RESEARCH_SCHEMA
from vla_wire import connect_vla
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_mobile_sparse_capture import SCHEMA
from .orchard_pregrasp_scores import extract, native_output, pack
from .orchard_sparse_depth_fit import MIN_MARGIN, depth_variant, pair_result


def score(source, fitted, out):
    bank = read(source)
    history = read(fitted)
    config = fitted.parent/"plan.json"
    p = read(config)
    signed = bank["inputs"]|history["inputs"]|fingerprints([source,fitted,config,Path(__file__)])
    require_hashes(signed)
    if bank["schema"] != SCHEMA or bank["pending"]:
        raise ValueError("Use a finished mobile observation bank")
    used = {r["tree"] for r in p["rows"]}
    if used & {r["tree"] for r in bank["rows"]}:
        raise ValueError("No V99 modelling tree can enter the mobile comparison")
    packed = []
    initial = Counter()
    for row in bank["rows"]:
        initial["attempts"] += 1
        if not row["complete"]:
            continue
        initial["complete"] += 1
        path = source.parent/row["id"]/"trial/sparse_capture.json"
        journal = read(path)
        if signed.get(str(path)) != fingerprints([path])[str(path)]:
            raise ValueError("Observation capture receipt changed")
        for verified, group in zip(row["groups"],journal["groups"],strict=True):
            frames = [extract(r,group["commanded"],journal,signed) for r in verified["raw"]]
            observations = [[pack(fr,RESEARCH_SCHEMA) for fr in frames],
                            [pack(depth_variant(fr),RESEARCH_SCHEMA) for fr in frames]]
            packed.append((row["tree"],verified,observations))
    if not packed:
        raise ValueError("No newly observed held-back mobile wrist frame to evaluate")
    out.mkdir(exist_ok=False,parents=True)
    modes = {"frozen":p["init"],"pinhole":p["init"]} | {k:read(Path(v))["model"] for k,v in history["methods"].items()}
    results, totals = {}, {}
    for key, adapter in modes.items():
        rows = []
        counts = Counter()
        with connect_vla(Path(adapter),out/f"{key}.log",whole_task=True) as policy:
            meta = policy.metadata
            if (meta["view_schema"] != RESEARCH_SCHEMA or meta["adapter_sha256"] != signed[adapter] or
                    meta["min_margin"] != MIN_MARGIN):
                raise ValueError("The fixed V99 action vocabulary, schema or margin changed")
            for tree,g,observations in packed:
                label = g["geometric_label"]
                scores = []
                for (x,s), ref, near in zip(observations[key == "pinhole"],g["raw"],g["near_cells"],strict=True):
                    result = policy.request(dict(views=base64.b64encode(x.tobytes()).decode("ascii"),
                                                 state=s.tolist(),instruction=ANNOTATED_INSTRUCTION))
                    vote = native_output(result["scores"],MIN_MARGIN)
                    scores.append(vote|dict(path=ref["path"],near_depth_cells=near))
                pair = [pair_result(label,[a,b]) for a,b in zip(scores,scores[1:])]
                counts.update(dict(groups=1,frames=len(scores),pairs=len(pair),
                    correct_frames=sum(v["action"]==label and v["accepted"] for v in scores),
                    correct_pairs=sum(v["correct_pair"] for v in pair),wrong_advance_pairs=sum(v["false_advance"] for v in pair),
                    aligned_pairs=len(pair) if label=="ADVANCE" else 0,
                    correct_aligned_pairs=sum(v["correct_pair"] for v in pair) if label=="ADVANCE" else 0))
                rows.append(dict(tree=tree,offset_m=g["offset_m"],label=label,index=g["index"],votes=scores,pairs=pair))
        totals[key],results[key] = dict(counts),rows
        print(json.dumps(dict(method=key, counts=counts)),flush=True)
    save(out/"comparison.json",dict(inputs=signed,admission=initial,totals=totals,rows=results,
        scope="New actual RGB-D at checked mobile arrivals; historical models are offline only. "
              "Repeated frames/offsets on the same tree are not independent trials. "
              "These labels concern pregrasp position, not stem contact or departure."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source","fitted","output"):
        p.add_argument("--"+key,required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    score(a.source,a.fitted,a.output)
