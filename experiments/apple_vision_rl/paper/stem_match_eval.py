"""Paired, tree-disjoint scoring of optical and early contact evidence."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from vla_wire import connect_vla
from .approach_benchmark import bundle, features, native
from .approach_capture import FOLDS, fingerprints, require_hashes
from .contact_learning import LAST_INPUT_SEC, observations
from .joint_stations import read, save
from .stem_match_observe import sensing
from .stem_match_plan import SCHEMA, comparable


MODES = ("relative_pose", "pooled_wrist", "jaw_depth_profile", "matched_jaw_depth", "depth_with_prior", "early_joint")
SEEDS = (184,619,936)
DEPTH_MODES = {"jaw_depth_profile","matched_jaw_depth","depth_with_prior"}


def matched(rows):
    return [(i,j) for i,a in enumerate(rows) if a["bilateral"] for j,b in enumerate(rows)
            if not b["bilateral"] and a["station"]==b["station"] and comparable(a["tcp"],a["base"],b["tcp"],b["base"])]


def metrics(rows, scores, accepted):
    trace = [dict(id=r["id"],tree=r["tree"],station=r["station"],outcome=r["observed_outcome"],
                  tcp_delta_mm=r["tcp_delta_m"]*1000,score=float(s),approved=bool(t))
             for r,s,t in zip(rows,scores,accepted,strict=True)]
    pair = matched(rows)
    concordance = [float(scores[i]>scores[j])+.5*float(scores[i]==scores[j]) for i,j in pair]
    return dict(positive=sum(r["bilateral"] for r in rows),negative=sum(not r["bilateral"] for r in rows),
                true=sum(r["bilateral"] and t["approved"] for r,t in zip(rows,trace)),
                false=sum(not r["bilateral"] and t["approved"] for r,t in zip(rows,trace)),
                matched=len(pair),paired_rank=float(np.mean(concordance)) if concordance else None,trace=trace)


def columns(rows, mode):
    key = {"relative_pose":"pose", "pooled_wrist":"visually", "early_joint":"early"}.get(mode,"metric")
    return np.stack([r[key] for r in rows]).astype(np.float32)


def fit(rows, mode, seed):
    torch.manual_seed(seed)
    x = columns(rows,mode)
    mean,spread = x.mean(0),np.maximum(x.std(0),.015)
    xi = torch.from_numpy((x-mean)/spread)
    wanted = torch.tensor([r["bilateral"] for r in rows],dtype=torch.float32)
    group = Counter((r["tree"],r["bilateral"]) for r in rows)
    counts = torch.tensor([1./group[(r["tree"],r["bilateral"])] for r in rows],dtype=torch.float32)
    model = nn.Sequential(nn.Linear(x.shape[1],16),nn.SiLU(),nn.Dropout(.12),nn.Linear(16,8),nn.SiLU(),nn.Linear(8,1))
    opt = torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.15)
    pair = [(i,j) for i,j in matched(rows) if not rows[i].get("prior") and not rows[j].get("prior")
            ] if mode in ("matched_jaw_depth","depth_with_prior") else []
    for _ in range(160):
        opt.zero_grad(set_to_none=True)
        score = model(xi).flatten()
        loss = F.binary_cross_entropy_with_logits(score,wanted,weight=counts/counts.mean())
        if pair:
            a,b = zip(*pair)
            loss += .45*F.softplus(.45-score[list(a)]+score[list(b)]).mean()
        loss.backward()
        opt.step()
    return model.eval(),mean,spread,len(pair)


def predict(model, mean, spread, mode, rows):
    with torch.no_grad():
        return model(torch.from_numpy((columns(rows,mode)-mean)/spread)).flatten().sigmoid().numpy()


def threshold(rows, scores, minimum):
    wrong = [float(x) for r,x in zip(rows,scores,strict=True) if not r["bilateral"]]
    if not wrong:
        raise ValueError("A gating threshold needs measured negative calibration probes")
    return max(minimum,float(np.nextafter(max(wrong),np.inf)))


def load_rows(book):
    folds, anchor = {k:[] for k in FOLDS},{}
    for r in book["rows"]:
        path = Path(r["preclose"])
        if r["anchor"] not in anchor:
            anchor[r["anchor"]] = bundle(Path(r["anchor"]))[:2]
        before,origin = anchor[r["anchor"]]
        open_frame,_,views,state = bundle(path)
        row = dict(r,observed_outcome=r["label"],bilateral=r["label"]=="bilateral",views=views,raw=state)
        row.update(features(open_frame,before,origin))
        with np.load(path,allow_pickle=False) as saved:
            row.update(tcp=saved["tcp_in_base"].tolist(),base=saved["base_in_world"].tolist())
            row["metric"],row["centering"],row["depth_support"] = sensing(saved["wrist_depth_m"])
        log = read(Path(r["contact"]))
        try:
            with np.load(r["closure_wrist"],allow_pickle=False) as recorded:
                early,jaw = observations(recorded,log["command_ns"])
            residue = early[:,-2:]
            avg = .5*np.sum(residue,axis=1)
            gap = np.abs(residue[:,0]-residue[:,1])
            row.update(jaw=jaw,early=np.r_[avg,gap,np.diff(avg),np.diff(gap)]/.004)
        except ValueError as exc:
            row["early_unusable"] = str(exc)
        folds[r["split"]].append(row)
    return folds


def prior_rows(path, trees):
    source = read(path)
    require_hashes(source["inputs"])
    rows,anchors = [],{}
    for row in source["rows"]:
        if row["tree"] not in trees or row["observed_outcome"]=="unknown":
            continue
        key = row["anchor"]
        if key not in anchors:
            anchors[key] = bundle(Path(key))[:2]
        frame = bundle(Path(row["preclose"]))[0]
        coordinate = features(frame,*anchors[key])
        if coordinate["along"] < .060:
            continue
        with np.load(row["preclose"],allow_pickle=False) as data:
            ff,center,count = sensing(data["wrist_depth_m"])
            if count >= 20:
                rows.append(dict(row,station="prior_"+row["station"],prior=True,
                    bilateral=row["observed_outcome"]=="bilateral",tcp=data["tcp_in_base"].tolist(),
                    base=data["base_in_world"].tolist(),metric=ff,centering=center,depth_support=count))
    return rows


def experiment(args, plan):
    book = read(args.audit)
    require_hashes(book["inputs"])
    if (book["schema"]!=SCHEMA or book["inputs"].get(str(args.roster.resolve()))!=plan["inputs"][str(args.roster.resolve())]
            or any(s.get("station_not_run",0) for s in book["counts"].values())):
        raise ValueError("Evaluate all attempts in the registered experimental cohort first")
    folds = load_rows(book)
    train,cal,test = (folds[k] for k in FOLDS)
    old = prior_rows(args.prior,read(args.roster)["groups"]["train"])
    args.output.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(2)
    results = {}
    if test:
        results["constant_terminal_geometry"] = metrics(test,[1.]*len(test),[True]*len(test))
        with connect_vla(args.adapter,args.output/"smolvla.log",whole_task=True) as worker:
            native_scores = native(test,worker)["trace"]
        results["smolvla"] = metrics(test,[r["score"] for r in native_scores],[r["given"] for r in native_scores])
    for mode in MODES:
        groups = [train,cal,test]
        if mode=="early_joint":
            groups = [[r for r in group if "early" in r] for group in groups]
        if mode in DEPTH_MODES:
            groups[0] = [r for r in train if r["depth_support"]>=20]
        if mode=="depth_with_prior":
            groups[0] = groups[0]+old
        if any({r["bilateral"] for r in g}!={False,True} for g in groups):
            results[mode] = dict(status="insufficient_class_support",counts=list(map(len,groups)))
            continue
        a,b,c = groups
        if mode in ("jaw_depth_profile","early_joint"):
            variable = "centering" if mode=="jaw_depth_profile" else "jaw"
            cutoff = threshold(b,[r[variable] for r in b],0.)
            raw = [r[variable] for r in c]
            results["analytic_"+variable] = dict(threshold=cutoff,score=metrics(c,raw,[s>=cutoff for s in raw]))
        candidates = []
        for seed in SEEDS:
            model,mean,spread,training_pairs = fit(a,mode,seed)
            why = threshold(b,predict(model,mean,spread,mode,b),.5)
            scores = [float(s) for s in predict(model,mean,spread,mode,c)]
            allowed = [s>=why and (mode not in DEPTH_MODES or r["depth_support"]>=20) for r,s in zip(c,scores,strict=True)]
            weight = args.output/f"{mode}_{seed}.npz"
            with weight.open("xb") as stream:
                np.savez_compressed(stream,mean=mean,spread=spread,
                    **{key:value.detach().numpy() for key,value in model.state_dict().items()})
            candidates.append(dict(seed=seed,cutoff=why,training_pairs=training_pairs,training_examples=len(a),
                                   weight=fingerprints((weight,)),score=metrics(c,scores,allowed)))
        results[mode] = candidates
    output = dict(schema=SCHEMA,source=fingerprints((args.audit,args.plan)),counts=book["counts"],reused_prior=len(old),results=results,
                  note="No variant was used to drive the robot; learned rows and geometric controls use the same measured probe labels.")
    save(args.output/"scores.json",output)
    print(json.dumps({mode:[(r["score"]["true"],r["score"]["false"],r["score"]["paired_rank"]) for r in rec]
                     for mode,rec in results.items() if isinstance(rec,list)}),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("roster","adapter","plan","prior"):
        p.add_argument("--"+key,required=True,type=Path)
    p.add_argument("--register",action="store_true")
    p.add_argument("--audit",type=Path)
    p.add_argument("--output",type=Path)
    args = p.parse_args()
    code = Path(__file__).resolve()
    plan = dict(inputs=fingerprints((args.roster,args.adapter,args.prior,code,code.with_name("stem_match_observe.py"))),
                modes=list(MODES),seeds=list(SEEDS),early_deadline_sec=LAST_INPUT_SEC,
                calibration="Exclude all calibration negatives before evaluating untouched test trees.",
                method="One side-symmetric depth profile in the known gripper frame; compare state, images and early jaw feedback separately.")
    if args.register and not args.plan.exists():
        save(args.plan,plan)
    elif args.register or args.audit is None or args.output is None or read(args.plan)!=plan:
        p.error("Save the frozen evaluation plan first, then supply the completed audit")
    else:
        experiment(args,plan)


if __name__=="__main__":
    main()
