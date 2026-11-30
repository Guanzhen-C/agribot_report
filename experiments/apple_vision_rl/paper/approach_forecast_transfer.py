"""Test earlier closure forecasting with archived weights on the new physical probes."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from .approach_benchmark import bundle, features
from .approach_capture import fingerprints, require_hashes
from .contact_learning import LABELS, MODES, LAST_INPUT_SEC, metrics, observations
from .contact_transfer import predict
from .joint_stations import read, save


def register(args):
    previous = read(args.previous)
    prior = read(args.prior_roster)
    roster = read(args.roster)
    if previous["status"]!="development_only":
        raise ValueError("Select an unchanged V17 development checkpoint, not a refit")
    used = set(prior["groups"]["train"]+prior["groups"]["calibration"]+[previous["pilot_tree"]])
    if used & set(roster["groups"]["test"]):
        raise ValueError("V17 fitting, pilot or threshold trees overlap this test")
    files = fingerprints((args.previous,args.prior_roster,args.roster,Path(__file__)))
    weights = previous["modes"]
    for mode in MODES:
        for member in weights[mode]:
            files[member["weights"]] = member["weights_sha256"]
    require_hashes(files)
    return dict(inputs=files,trees=roster["groups"]["test"],last_input_sec=LAST_INPUT_SEC,near_tip_m=.063,
                endpoint="Persistent bilateral contact; only measurements before the V17 forecast deadline. No model or threshold update.")


def run(args, plan):
    weights = read(args.previous)["modes"]
    archive = read(args.audit)
    require_hashes(archive["inputs"])
    if (archive["inputs"].get(str(args.roster.resolve()))!=plan["inputs"][str(args.roster.resolve())] or
            archive["totals"]["test"].get("station_not_run",0)):
        raise ValueError("Use the complete prospective audit for transfer")
    rows, counts, anchors = [],Counter(),{}
    for r in archive["rows"]:
        if r["split"]!="test":
            continue
        outcome = r["observed_outcome"]
        counts[outcome] += 1
        if outcome not in LABELS:
            continue
        raw = read(Path(r["close_feedback"]))
        try:
            with np.load(r["closure_wrist"],allow_pickle=False) as recorded:
                x,jaw = observations(recorded,raw["command_ns"])
        except ValueError:
            counts["forecast_unusable"] += 1
            continue
        if r["anchor"] not in anchors:
            anchors[r["anchor"]] = bundle(Path(r["anchor"]))[:2]
        anchor, q = anchors[r["anchor"]]
        state = bundle(Path(r["preclose"]))[0]
        advance = features(state,anchor,q)["along"]
        rows.append(dict(id=r["id"],station=r["station"],tree=r["tree"],label=outcome,
                         wanted=LABELS[outcome],features=x,jaw=jaw,advance=advance))
    cohorts = {"all":rows,"near_tip":[r for r in rows if r["advance"]>=plan["near_tip_m"]]}
    results = {}
    torch.set_num_threads(2)
    for name, probes in cohorts.items():
        if not probes:
            continue
        table = {"jaw_rule":metrics(probes,[r["jaw"] for r in probes],weights["jaw_rule"]["threshold"])}
        for mode in MODES:
            table[mode] = [dict(seed=m["seed"],**metrics(probes,predict(Path(m["weights"]),probes,mode,m["seed"]),m["threshold"]))
                           for m in weights[mode]]
        results[name] = table
    save(args.output,dict(plan=fingerprints((args.plan,args.audit)),counts=counts,eligible=len(rows),results=results))
    print(json.dumps(dict(eligible=len(rows),counts=counts,scope=list(results))),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("previous","prior-roster","roster","plan"):
        p.add_argument("--"+field,type=Path,required=True)
    p.add_argument("--register",action="store_true")
    p.add_argument("--audit",type=Path)
    p.add_argument("--output",type=Path)
    args = p.parse_args()
    plan = register(args)
    if args.register and not args.plan.exists():
        save(args.plan,plan)
    elif args.register or args.audit is None or args.output is None or read(args.plan)!=plan:
        p.error("Use new registration, or a frozen plan and completed audit")
    else:
        run(args,plan)


if __name__ == "__main__":
    main()
