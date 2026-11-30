"""Fit and replay side selection on the original tree folds and acquired views."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_anchor_route_audit import OBSERVED, frame_receipt
from .orchard_anchor_route_bank import MENU, T_SIM_NS, T_WALL_NS
from .orchard_anchor_route_value import PRICE, SCHEMA as PREVIOUS, SEEDS, backward, complete_rows, context, metrics
from .orchard_cylindrical_center import load_fit
from .orchard_fixture_feasibility import SIDES
from .orchard_matched_fixture_audit import AUDIT
from .orchard_matched_fixture_capture import PROFILES


SCHEMA = "matched-branch-tree-grouped-value-v75"
GESTURES = ("one_stage","fitted_q")


def freeze(verified, prior, optics, root):
    old, new = read(prior),read(verified)
    prior_data = prior.parent/"physical_transitions.json"
    if (old["schema"]!=PREVIOUS or new["schema"]!=AUDIT or str(prior_data) not in old["inputs"] or
            {w["seed"] for w in old["trained"]}!=set(SEEDS)):
        raise ValueError("Expected the fixed three-seed predecessor and the measured crossed trial")
    signed = old["inputs"]|new["inputs"]|fingerprints([verified,prior,prior_data,optics,Path(__file__)])
    require_hashes(signed)
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",dict(schema=SCHEMA,inputs=signed,source=str(verified),prior=str(prior),
         old_data=str(prior_data),optics=str(optics),seeds=SEEDS,price=PRICE,actions=SIDES,
         groups={str(c["tree"]):c["split"] for c in new["cases"]},
         scope="Previously exposed development trees. Keep original train, calibration and test grouping. "
               "Replay compares fixed sides, depth, frozen old weights and two matched-menu refits."))


def timed_option(item, setup, signed):
    goal = item.get("goals")
    opt = item|dict(goal=goal)
    if opt["status"]!="motion_budget_exceeded":
        return opt
    o = read(Path(opt["source"]))
    if (opt["source"] not in signed or not o["returned"] or o["reached_legs"]!=4 or
            o["frame_end_ns"]<=o["begin_ns"]+T_SIM_NS or o["elapsed_wall_s"]*1e9>T_WALL_NS):
        return opt
    first = o["frames"]["first"]
    seen = max(first["matched_ns"])-o["begin_ns"]
    if not 0<seen<T_SIM_NS or not 0<o["reserved_s"]<T_SIM_NS*1e-9:
        return opt
    frame_receipt(first,goal[0],setup["base"],signed)
    return opt|dict(status=OBSERVED,frames=dict(first=first),elapsed_s=T_SIM_NS*1e-9,useful=False,
                    actual_outcome="measured_terminal_deadline_overrun")


def paired_context(case,profile,optics,signed):
    row = case["conditions"][profile]
    setup = case["actual_setup"] or {}
    opts = {k:timed_option(o,setup,signed) for k,o in row["options"].items()}
    # The earlier extractor expects four keys. These two ineligible actions are not physical vetoes.
    masked = {k:opts[k] if k in SIDES else dict(status="planner_rejected",outside_comparison=True) for k in MENU}
    selected = dict(tree=case["tree"],site=case["site"],split=case["split"],profile=profile,
                    mechanism_pilot=True,initial=row["initial"],options=masked,**{
                        k:setup.get(k) for k in ("base","origin","terminal")})
    return context(selected,optics)|dict(bank="crossed_measured",
        timeouts=[k for k,o in opts.items() if o.get("actual_outcome")])


def model_from(path):
    with np.load(path,allow_pickle=False) as f:
        net = nn.Sequential(nn.Linear(f["mean"].size,12),nn.Tanh(),nn.Linear(12,1))
        net.load_state_dict({k:torch.from_numpy(f[k]) for k in ("0.weight","0.bias","2.weight","2.bias")})
        return net.eval(),f["mean"],f["sd"]


def fixed(rows,side):
    details = []
    for row in rows:
        o = row["transitions"].get(side)
        go = bool(o and o["anchor_ready"])
        times = o["elapsed_s" if go else "first_s"] if o else 0.
        useful = bool(o and go and o["useful"])
        details.append(dict(tree=row["tree"],profile=row["profile"],choice=side if o else None,continued=go,
                            useful=useful,time_s=times,utility=float(useful)-PRICE*times,status=row["status"]))
    have = [r for r in details if r["status"]=="available"]
    eligible = sorted({r["tree"] for r in have})
    values = [np.mean([r["utility"] for r in have if r["tree"]==t]) for t in eligible]
    return dict(locked=len(rows),measured_contexts=len(have),useful=sum(r["useful"] for r in details),
                tree_mean_utility=float(np.mean(values)) if values else None,rows=details)


def compare(tree_rows,heads):
    return {name:{key:metrics(rows,name,heads) for key,rows in tree_rows.items()} for name in GESTURES}


def fit(root):
    protocol = root/"protocol.json"
    cfg = read(protocol)
    if cfg["schema"]!=SCHEMA:
        raise ValueError("Expected the original paired replay registration")
    signed = cfg["inputs"]|fingerprints([protocol])
    require_hashes(signed)
    data, old = read(Path(cfg["source"])),read(Path(cfg["prior"]))
    earlier = read(Path(cfg["old_data"]))["rows"]
    torch.set_num_threads(2)
    optic = load_fit(Path(cfg["optics"]))
    new = [paired_context(c,p,optic,signed) for c in data["cases"] for p in PROFILES]
    old_train = [r|dict(transitions={k:a for k,a in r["transitions"].items() if k in SIDES},bank="old_natural")
                 for r in earlier if r["split"]=="train" and r["profile"]=="natural" and r["status"]=="available"]
    candidates = {"old_only":old_train,"new_crossed":old_train+[r for r in new if r["split"]=="train" and
                                                              r["status"]=="available"]}
    test = {"controlled":[r for r in new if r["split"]=="test" and r["profile"]!="natural"],
            "natural":[r for r in new if r["split"]=="test" and r["profile"]=="natural"]}
    if any(a["split"]!="train" or cfg["groups"].get(str(a["tree"]))!="train"
           for rows in candidates.values() for a in rows):
        raise ValueError("An originally held-out tree cannot enter training")
    control = {m:{k:(fixed(r,m) if m in SIDES else metrics(r,m)) for k,r in test.items()}
               for m in (*SIDES,"projection","oracle")}
    trained = {"original":[],**{k:[] for k in candidates}}
    for w in old["trained"]:
        heads = {name:model_from(Path(path)) for name,path in w["weights"].items()}
        trained["original"].append(dict(seed=w["seed"],results=compare(test,heads)))
    for method, rows in candidates.items():
        for seed in SEEDS:
            net = backward(complete_rows(rows),seed)
            if net is None:
                continue
            weights = {}
            for name,(head,mean,sd) in net.items():
                dest = root/f"{method}_{name}_{seed}.npz"
                np.savez_compressed(dest,mean=mean,sd=sd,**{k:v.detach().numpy() for k,v in head.state_dict().items()})
                signed |= fingerprints([dest])
                weights[name] = str(dest)
            trained[method].append(dict(seed=seed,weights=weights,results=compare(test,net)))
    rows = root/"causal_features.json"
    save(rows,dict(inputs=signed,training=candidates,evaluation=test,
                   scope="Sensor features use current RGB-D, checked goals and first exposure only. No twig labels, "
                         "native truth, depth support count or late frames enter inference."))
    signed |= fingerprints([rows])
    out = root/"scores.json"
    summary = dict(training={k:dict(trees=sorted({r["tree"] for r in v if r["transitions"]}),
                  contexts=sum(bool(r["transitions"]) for r in v),transitions=sum(len(r["transitions"]) for r in v))
                  for k,v in candidates.items()},test={k:Counter(r["status"] for r in v) for k,v in test.items()})
    save(out,dict(schema=SCHEMA,inputs=signed,coverage=summary,controls=control,trained=trained,
                  limitation="No new policy-actuated observations or contact authority. Tweaked development geometry "
                             "on original held-out folds, not a blinded field or mobile harvest success measure."))
    print(json.dumps(summary|dict(control={k:v["controlled"]["useful"] for k,v in control.items()},
         fitted={k:[{m:r["results"][m]["controlled"]["useful"] for m in GESTURES} for r in v] for k,v in trained.items()})),
         flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","fit"))
    for name in ("root","verified","prior","optics"):
        p.add_argument("--"+name,required=name=="root",type=lambda s:Path(s).resolve())
    a = p.parse_args()
    if a.command=="freeze":
        freeze(a.verified,a.prior,a.optics,a.root)
    else:
        fit(a.root)
