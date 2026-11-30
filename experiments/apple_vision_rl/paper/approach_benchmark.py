"""Compare pre-closure recognition on physically matched, tree-disjoint orchard probes."""

import argparse
import base64
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from task_vla_wire import ANNOTATED_INSTRUCTION, Action, GripFeedback, RESEARCH_SCHEMA, encode_feedback, task_views
from vla_wire import connect_vla
from .approach_capture import FOLDS, fingerprints, require_hashes
from .approach_plan import SCHEMA
from .joint_stations import read, save
from .timing_cues import distance_rule, measure


MODES = ("wrist_snapshot", "relative_state", "anchored_fusion", "matched_fusion")
SEEDS = (317, 741, 1271)
ALONG_MIN_M = (.055,.060,.063,.065,.068,.070,.072)
ACROSS_MAX_M = (.002,.003,.004,.005,.007,.010,.014)
PAIR_M = .006


def bundle(path):
    with np.load(path, allow_pickle=False) as data:
        stamp = int(data["depth_ns"])
        joint_ns = int(data["joint_ns"])
        if not (0 <= stamp-joint_ns <= 110_000_000 and abs(int(data["overview_ns"])-stamp) <= 160_000_000 and
                abs(int(data["wrist_rgb_ns"])-stamp) <= 65_000_000):
            raise ValueError("Wrist image and measured joints were not synchronized causally")
        tcp, joints = data["tcp_in_base"], data["joints"]
        q = Rotation.from_quat(tcp[3:])
        raw = np.asarray([*(joints[-2:]/.0089), *(2.*tcp[:3]), *q.apply([0.,0.,1.]),
                          *np.sin(joints[:6]), *np.cos(joints[:6]), 1., 0., 0., 0.], np.float32)
        views = task_views(data["wrist_rgb"], data["wrist_depth_m"], data["overview_rgb"])
        return measure(views,raw), q, views, raw


def features(data, anchor, q):
    rel = q.inv().apply(data.xyz-anchor.xyz)
    across = float(np.linalg.norm(rel[:2]))
    similarity = float(np.dot(data.axis, anchor.axis))
    pose = np.r_[rel/.075, across/.075, 1.-similarity, data.opening].astype(np.float32)
    return dict(along=float(rel[2]), across=across, alignment=similarity, open=bool(min(data.opening)>=.78),
                pose=pose, visually=data.visual.astype(np.float32),
                fusion=np.r_[pose, data.visual, data.visual-anchor.visual].astype(np.float32))


def matched_pairs(rows):
    return [(i,j) for i,a in enumerate(rows) if a["bilateral"] and a["along"]>=.060
            for j,b in enumerate(rows) if not b["bilateral"] and b["along"]>=.060 and
            a["station"]==b["station"] and abs(a["along"]-b["along"])<=PAIR_M]


def score_geometry(row, minimum, maximum):
    if not row["open"] or row["alignment"] < .985:
        return -1.
    return min(row["along"]-minimum, .091-row["along"], maximum-row["across"])


def best_geometry(cal):
    candidates = []
    for minimum in ALONG_MIN_M:
        for maximum in ACROSS_MAX_M:
            authorized = [r for r in cal if score_geometry(r, minimum, maximum)>=0.]
            if all(r["bilateral"] for r in authorized):
                candidates.append((len(authorized),-maximum,minimum))
    if not candidates:
        return None
    _, negate_max, minimum = max(candidates)
    return minimum,-negate_max


def metrics(rows, scalar, authorized):
    trace = [dict(id=r["id"],tree=r["tree"],station=r["station"],outcome=r["observed_outcome"],
                  actual=r["bilateral"], along_mm=r["along"]*1000,across_mm=r["across"]*1000,
                  score=float(s),given=bool(on)) for r,s,on in zip(rows,scalar,authorized,strict=True)]
    pairs = matched_pairs(rows)
    rank = [(float(scalar[i]>scalar[j])+.5*float(scalar[i]==scalar[j])) for i,j in pairs]
    return dict(observations=len(trace),trees=sorted({r["tree"] for r in trace}),positive=sum(r["actual"] for r in trace),
                negative=sum(not r["actual"] for r in trace), admitted_positive=sum(r["actual"] and r["given"] for r in trace),
                admitted_negative=sum(not r["actual"] and r["given"] for r in trace),
                near_tip_negative=sum(not r["actual"] and r["along_mm"]>=63 for r in trace),
                admitted_near_tip_negative=sum(not r["actual"] and r["given"] and r["along_mm"]>=63 for r in trace),
                matched_pairs=len(rank),within_station_preference=float(np.mean(rank)) if rank else None,trace=trace)


def values(rows, mode):
    key = {"wrist_snapshot":"visually", "relative_state":"pose"}.get(mode, "fusion")
    return np.stack([r[key] for r in rows])


def fit(rows, mode, seed):
    torch.manual_seed(seed)
    x = values(rows,mode)
    mean, spread = x.mean(0), np.maximum(x.std(0),.015)
    xi = torch.from_numpy((x-mean)/spread)
    label = torch.tensor([r["bilateral"] for r in rows],dtype=torch.float32)
    group = Counter((r["tree"],r["bilateral"]) for r in rows)
    weight = torch.tensor([1./group[(r["tree"],r["bilateral"])] for r in rows],dtype=torch.float32)
    model = nn.Sequential(nn.Linear(x.shape[1],32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,1))
    optimizer = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.12)
    pairs = matched_pairs(rows) if mode=="matched_fusion" else []
    positive, negative = zip(*pairs) if pairs else ([],[])
    for _ in range(220):
        optimizer.zero_grad(set_to_none=True)
        logits = model(xi).flatten()
        loss = F.binary_cross_entropy_with_logits(logits,label,weight=weight/weight.mean())
        if pairs:
            loss += .35*F.softplus(.6-(logits[list(positive)]-logits[list(negative)])).mean()
        loss.backward()
        optimizer.step()
    return model,mean,spread,len(pairs)


def predict(model, mean, spread, mode, rows):
    with torch.no_grad():
        return model(torch.from_numpy((values(rows,mode)-mean)/spread)).sigmoid().flatten().numpy()


def native(rows, client):
    estimates, given = [], []
    min_margin = client.metadata["min_margin"]
    for r in rows:
        view,state = encode_feedback(r["raw"],r["views"],GripFeedback(),client.metadata["view_schema"])
        out = client.request(dict(views=base64.b64encode(view.tobytes()).decode("ascii"),state=state.tolist(),
                                  instruction=ANNOTATED_INSTRUCTION))
        scores = out["scores"]
        margin = scores[Action.CLOSE]-max(s for i,s in enumerate(scores) if i!=Action.CLOSE)
        estimates.append(margin)
        given.append(out["action"]==int(Action.CLOSE) and out["margin"]>=min_margin)
    return metrics(rows,estimates,given)


def design(args):
    return dict(schema=SCHEMA, inputs=fingerprints((args.roster,args.adapter,Path(__file__))),
                modes=MODES, seeds=SEEDS, near_matched_m=PAIR_M, forward_grid_m=ALONG_MIN_M, lateral_grid_m=ACROSS_MAX_M,
                endpoint="Bilateral native stem contact after closing; only causal open images and joints at inference.",
                controls="Fixed geometry and calibrated best geometry, native SmolVLA, equal-budget heads. Never drive a controller.",
                acceptance="Maximum score on calibration negatives is excluded; fit and tune no test trees.")


def run(args, plan):
    data, roster = read(args.audit), read(args.roster)
    require_hashes(data["inputs"])
    if (data["schema"]!=SCHEMA or data["inputs"].get(str(args.roster.resolve()))!=plan["inputs"][str(args.roster.resolve())] or
            any(x.get("station_not_run",0) for x in data["totals"].values())):
        raise ValueError("Use the complete audited cohort from the frozen roster")
    cohorts = {key:[] for key in FOLDS}
    anchors = {}
    for item in data["rows"]:
        split, outcome = item["split"],item["observed_outcome"]
        if item["tree"] not in roster["groups"][split]:
            raise ValueError("Unexpected orchard tree in evaluation split")
        if outcome=="unknown":
            continue
        key = item["anchor"]
        if key not in anchors:
            anchors[key] = bundle(Path(key))[:2]
        anchor,origin = anchors[key]
        current,_,views,raw = bundle(Path(item["preclose"]))
        cohorts[split].append(item | features(current,anchor,origin) | dict(bilateral=outcome=="bilateral",
             close_rule=distance_rule(current,anchor)==Action.CLOSE,views=views,raw=raw))
    source = dict(audit=str(args.audit.resolve()), audit_sha256=fingerprints((args.audit,))[str(args.audit.resolve())],
                  totals=data["totals"], counted={k:dict(Counter(r["observed_outcome"] for r in v)) for k,v in cohorts.items()})
    recorded = args.output.resolve()
    recorded.mkdir(parents=True,exist_ok=False)
    results = {}
    test = cohorts["test"]
    cal = cohorts["calibration"]
    train = cohorts["train"]
    if test:
        fixed = [score_geometry(r,.063,.014) for r in test]
        results["fixed_geometry"] = metrics(test,fixed,[r["close_rule"] for r in test])
        with connect_vla(args.adapter,recorded/"smolvla.log",whole_task=True) as client:
            if client.metadata["view_schema"] != RESEARCH_SCHEMA:
                raise ValueError("The replay needs the established feedback schema")
            results["native_smolvla"] = native(test,client)
    if not all({r["bilateral"] for r in rows}=={False,True} for rows in cohorts.values()):
        save(recorded/"scores.json",source | dict(status="insufficient_fold_support",results=results))
        print(json.dumps(source["counted"]),flush=True)
        return
    geometry = best_geometry(cal)
    scores = [score_geometry(r,*geometry) if geometry else -1. for r in test]
    results["calibrated_geometry"] = dict(gate=geometry, evidence=metrics(test,scores,[x>=0 for x in scores]))
    torch.set_num_threads(2)
    for mode in MODES:
        results[mode]=[]
        for seed in SEEDS:
            model,mean,spread,pairs = fit(train,mode,seed)
            pred = predict(model,mean,spread,mode,cal)
            incorrect = [float(p) for r,p in zip(cal,pred,strict=True) if not r["bilateral"]]
            threshold = max(.5,float(np.nextafter(max(incorrect),np.inf)))
            scores = predict(model,mean,spread,mode,test)
            path = recorded/f"{mode}_{seed}.npz"
            with path.open("xb") as stream:
                np.savez_compressed(stream,mean=mean,spread=spread,**{k:v.detach().numpy() for k,v in model.state_dict().items()})
            results[mode].append(dict(seed=seed,threshold=threshold,training_pairs=pairs,weights=fingerprints((path,)),
                evidence=metrics(test,scores,[float(x)>=threshold for x in scores])))
    save(recorded/"scores.json",source | dict(status="complete",results=results))
    print(json.dumps(dict(counted=source["counted"],test_matched_pairs=len(matched_pairs(test)),
        scores={k:[(x["evidence"]["admitted_positive"],x["evidence"]["admitted_negative"]) for x in v]
                for k,v in results.items() if isinstance(v,list)})),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("roster","adapter","plan"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--register",action="store_true")
    parser.add_argument("--audit",type=Path)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    plan = design(args)
    if args.register:
        if args.plan.exists():
            raise ValueError("Do not rewrite a registered analysis")
        save(args.plan,plan)
    elif args.audit is None or args.output is None or read(args.plan)!=json.loads(json.dumps(plan)):
        parser.error("Replay must use the preregistered analysis and its audited cohort")
    else:
        run(args,plan)


if __name__ == "__main__":
    main()
