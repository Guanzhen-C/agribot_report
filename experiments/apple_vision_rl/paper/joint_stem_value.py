"""Controlled identity-only versus joint identity/stem value learning."""

import argparse
from collections import Counter
from dataclasses import replace
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from . import wrist_view_q as wrist
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_stations import read, save
from .stem_counterfactual_views import SCHEMA as PAIRED


SCHEMA = "joint-stem-identification-view-utility-v1"
PARTIAL_REWARD = .20


def tag(e):
    return replace(e,views={i:r|dict(target=r["target"]|dict(action_index=i) if r["target"] is not None else None)
                            for i,r in e.views.items()})


def quality(e, h, labels):
    pair = wrist.admission(e.views,h)
    if pair is None or wrist.result(e,h)!="correct":
        return None
    return [labels[e.tree,x["action_index"]] for x in pair]


def revalue(levels, labels):
    adjusted = {}
    for horizon,rows in levels.items():
        out = []
        for e,h,a,after,reward,state in rows:
            if state=="correct" and not all(r["strong"] for r in quality(e,after,labels)):
                reward -= 1.-PARTIAL_REWARD
            out.append((e,h,a,after,reward,state))
        adjusted[horizon] = out
    return adjusted


def evaluate(policy, cases, labels):
    result = wrist.replay(policy,cases)
    scored = []
    for e,row in zip(cases,result["rows"],strict=True):
        outcomes = quality(e,row["action_order"],labels)
        possible = [h for n in (2,3) for h in itertools.permutations(wrist.ACTIONS,n)
                    if not any(wrist.admission(e.views,h[:k]) for k in range(1,n))]
        joint_exists = any(all(r["strong"] for r in q) for p in possible if (q:=quality(e,p,labels)) is not None)
        row.update(stem_spans_m=[q["axial_span_m"] for q in outcomes] if outcomes is not None else None,
                   strong_pair=outcomes is not None and all(q["strong"] for q in outcomes),available_strong_pair=joint_exists)
        scored.append(row)
    count = len(scored)
    return result|dict(strong_pairs=sum(r["strong_pair"] for r in scored),joint_oracle_available=sum(r["available_strong_pair"] for r in scored),
                       mean_camera_distance_m=sum(r["movement_m"] for r in scored)/count,
                       mean_actions=sum(len(r["action_order"]) for r in scored)/count)


def labelled_views(data, source):
    cfg = read(source)
    require_hashes(cfg["inputs"])
    heads = [data/"protocol.json",data/"summary.json"]
    if cfg["schema"]!=PAIRED or any(cfg["inputs"].get(str(p))!=file_hash(p) for p in heads):
        raise ValueError("The same unchanged native camera frames are required in the two rewards")
    cases, files = wrist.episodes(data)
    cubes = {k:[tag(e) for e in batch] for k,batch in cases.items()}
    expected = {(e.tree,i) for case in cubes.values() for e in case for i in wrist.ACTIONS}
    records = {(r["tree"],r["action"]):r for r in cfg["records"]}
    if expected!=set(records) or len(records)!=len(cfg["records"]):
        raise ValueError("Missing counterfactuals may not disappear from the data denominator")
    sources = cfg["inputs"]|files|fingerprints([source,Path(__file__)])
    for info in records.values():
        if "error" in info:
            raise ValueError("A labelled comparison requires the observed counterpart; do not drop views")
        pair = {info["native"]:info["native_sha256"],info["counterfactual"]:info["sha256"]}
        require_hashes(pair)
        sources.update(pair)
    return cubes,records,sources


def run(data, labels_file, output):
    folds, labels, files = labelled_views(data,labels_file)
    output.mkdir(exist_ok=False,parents=True)
    original = wrist.transitions(folds["train"])
    joint = revalue(original,labels)
    settings = []
    results = {fold:{"fixed_order":evaluate(lambda e,h,legal:legal[0],cases,labels)} for fold,cases in folds.items()}
    for name, levels, visual in (("identity_rgbd",original,True),("joint_geometry",joint,False),("joint_rgbd",joint,True)):
        for seed in wrist.SEEDS:
            net, loss = wrist.train(levels,visual,seed)
            model = output/f"{name}_{seed}.npz"
            tensors = {f"horizon_{h}_{k}":v.detach().numpy() for h,estimator in net.items() for k,v in estimator.state_dict().items()}
            np.savez_compressed(model,**tensors,schema=SCHEMA,use_vision=visual,actions=wrist.HYPOTHESES)
            settings.append(dict(name=name,seed=seed,loss=loss,weights=str(model),sha256=file_hash(model)))
            for fold,cases in folds.items():
                results[fold][model.stem] = evaluate(lambda e,h,legal:wrist.act(net,e,h,legal,visual),cases,labels)
    save(output/"comparison.json",dict(schema=SCHEMA,sources=files,settings=settings,results=results,
        labels_by_fold={f:dict(Counter("strong" if labels[e.tree,i]["strong"] else "weak"
                        for e in cases for i in wrist.ACTIONS)) for f,cases in folds.items()},
        scope="Counterfactual reward labels only. Image-based policy never receives stem mask, IDs or true pose. No arm motion."))
    print(json.dumps({k:{"identified":v["outcomes"].get("correct",0),"joint":v["strong_pairs"],
                         "oracle":v["joint_oracle_available"],"distance_m":v["mean_camera_distance_m"]}
                         for k,v in results["holdout"].items()}),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("views","labels","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    run(a.views,a.labels,a.output)


if __name__=="__main__":
    main()
