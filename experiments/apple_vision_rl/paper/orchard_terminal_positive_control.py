"""Freeze a known completed route as a positive live control for the new mask."""

import argparse
import json
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_terminal_live_trial import SCHEMA


def freeze(root, output):
    manifest = root/"comparison.json"
    success = root/"verified_pairs.json"
    head = root/"conditioned_terminal/report.json"
    cfg, prior, model = read(manifest),read(success),read(head)
    require_hashes(cfg["inputs"]|prior["inputs"]|model["inputs"])
    defined = [r for r in prior["runs"] if r["mobile"]["full_task"] and r["method"]=="learned"]
    case = min(defined,key=lambda r:r["tree"])
    tree,method = case["tree"],case["method"]
    if tree in model["fit_trees"] or tree in model["threshold_trees"]:
        raise ValueError("Positive control must still be disjoint from the terminal fit")
    entry, = [r for r in cfg["rows"] if r["tree"]==tree and r["final_status"]=="scheduled"]
    original = root/f"tree_{tree:03d}"/method
    old = read(original/"trial.json")
    require_hashes(old["inputs"])
    output.mkdir(exist_ok=False,parents=True)
    dest = output/f"tree_{tree:03d}"/method
    dest.mkdir(parents=True)
    p = output/"comparison.json"
    scope = ("Post-diagnostic positive control on the original successful route, not generalization or evidence that "
             "the new head rescues the native occlusion failure. Only the late mask changes.")
    sign = fingerprints([Path(__file__),manifest,success,head,original/"trial.json"])
    save(p,cfg|dict(inputs=cfg["inputs"]|sign,rows=[entry|dict(order=[method])],terminal_head_schema=SCHEMA,
                    conditioned_report=str(head),selected_case=dict(tree=tree,method=method),scope=scope))
    cohort = dest/"cohort.json"
    save(cohort,read(original/"cohort.json"))
    save(dest/"trial.json",old|dict(inputs=old["inputs"]|sign|fingerprints([cohort,p])))
    print(json.dumps(dict(tree=tree,method=method,scope="native positive control")),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root","output"):
        p.add_argument("--"+n,type=Path,required=True)
    a = p.parse_args()
    freeze(a.root.resolve(),a.output.resolve())


if __name__=="__main__":
    main()
