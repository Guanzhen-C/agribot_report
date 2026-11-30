"""Fit a phase-balanced SmolVLA adapter to measured wrist appearance pairs."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from task_vla_wire import Action, GripFeedback, RESEARCH_SCHEMA, encode_feedback, task_views
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_stations import read, save
from .stem_match_plan import pose_gap
from .terminal_view_capture import compose


SCHEMA = "wrist-consistency-matched-flow-v87"
# Mirror the sealed capture and control contracts without importing ROS in the training ABI.
CAPTURE = "fresh-synchronous-wrist-pairs-v87"
PAIR_WINDOW_NS, RGB_DEPTH_NS = 65_000_000, 25_000_000
BORDER, SUMMARY = 8, slice(26,28)
MODES = ("matched_flow","paired_flow")
STEPS, LR, SEED, PAIR_WEIGHT = 96, 2e-5, 2409, .45


def freeze(source, init, root):
    path = source/"protocol.json"
    doc=read(path)
    if doc["schema"]!=CAPTURE or init.name!="candidate_task.safetensors":
        raise ValueError("Use the sealed paired capture and the native compiled action adapter")
    require_hashes(doc["inputs"])
    prior=read(Path(doc["plan"]))
    files, rows = [], []
    for job in doc["jobs"]:
        file = source/(job["id"]+".json")
        receipt = read(file)
        sig=receipt["inputs"]
        require_hashes(sig)
        if receipt["input"]!=job or job["tree"] in doc["excluded"]:
            raise ValueError("Observed record does not match its disjoint registered tree")
        files.append(file)
        record=dict(job=job,error=receipt.get("error"),data=None,pairs=[])
        # Retain verified individual phases if a different phase was not synchronized.
        if receipt["returncode"]==0 and receipt.get("data"):
            if receipt["data"] not in sig or any(p["paired"] not in sig for p in receipt["pairs"]):
                raise ValueError("Recorded demonstration or second sensor does not belong to this run")
            record.update(data=receipt["data"],pairs=receipt["pairs"],inputs=sig)
        rows.append(record)
    train = [r for r in rows if r["job"]["split"]=="train"]
    positives = {r["job"]["tree"] for r in train if any(p["action"]=="CLOSE" for p in r["pairs"])}
    if len(positives)<3 or any(r["job"]["tree"]==227 for r in rows):
        raise ValueError("Need three independent training trees with physically verified close pairs")
    signed=doc["inputs"] | fingerprints([path,init,Path(__file__),*files])
    for r in rows:
        signed |= r.get("inputs",{})
    require_hashes(signed)
    root.mkdir(parents=True,exist_ok=False)
    rehearsal = [r["path"] for k in ("old_train","train") for r in prior[k]]
    save(root/"plan.json",dict(schema=SCHEMA,inputs=signed,init=str(init),cases=rows,rehearsal=rehearsal,
                              prior_calibration=prior["old_cal"],steps=STEPS,seed=SEED,lr=LR,paired_weight=PAIR_WEIGHT,
         scope="Both methods see the exact same paired acquisitions, same boundary-statistic stress and older "
               "behavior rehearsal, noise, number of steps, initialization and learning rates. "
               "Only the paired denoising consistency loss differs."))
    print(json.dumps(dict(paired_by_fold={s:sum(len(r["pairs"]) for r in rows if r["job"]["split"]==s)
                                         for s in ("train","calibration","test")},
                          training_close_trees=sorted(positives))),flush=True)


def pair(record, step):
    """Re-encode actual nominal and perturbed cameras with identical physical state."""
    with (np.load(record["data"],allow_pickle=False) as d,
          np.load(step["paired"],allow_pickle=False) as second,
          np.load(step["raw"],allow_pickle=False) as first):
        index = step["step"]
        aid = Action(int(d["actions"][index]))
        t,u,v = int(second["depth_ns"]),int(second["rgb_ns"]),int(second["original_depth_ns"])
        before = compose(second["before_base"],second["before_tcp"])
        after = compose(second["after_base"],second["after_tcp"])
        delta,turn = pose_gap(before,after)
        if (delta>.001 or turn>.010 or abs(t-u)>RGB_DEPTH_NS or abs(t-v)>PAIR_WINDOW_NS or
                v!=int(first["depth_stamp_ns"]) or aid.name!=step["action"] or second["phase"].item()!=step["phase"] or
                np.max(np.abs(second["before_joints"]-second["after_joints"]))>.0005):
            raise ValueError("Pair has no support at the same measured phase")
        prior = GripFeedback()
        for raw, action in zip(d["state"][:index],d["actions"][:index],strict=True):
            prior.encode(raw)
            prior.completed(Action(int(action)))
        raw = d["state"][index]
        replace = task_views(second["wrist_rgb"],second["wrist_depth_m"],first["overview_rgb"])
        x,k = encode_feedback(raw,d["views"][index],prior,RESEARCH_SCHEMA)
        y,j = encode_feedback(raw,replace,prior,RESEARCH_SCHEMA)
        return dict(action=aid,source=step["paired"],nominal=step["raw"],tree=record["job"]["tree"],
                    x=x,y=y,k=k,j=j,text=d["instruction"].item(),skew_ns=abs(t-v))


def boundary_variant(state, rng):
    """An independently sampled invalid side-strip summary; not a new physical observation."""
    col = rng.integers(0,BORDER)
    if rng.integers(2):
        col = 255-col
    # The summary encoder amplifies the lateral feature by 2.5 in this native schema.
    result = state.copy()
    result[SUMMARY] = [(col-128.)/48.*2.5,rng.integers(25,61)/176.]
    return result


def border_baseline(image,state):
    occupied = np.flatnonzero(np.any(image[1,0],axis=0))
    if occupied.size and state[27]>0. and (occupied[-1]<BORDER or occupied[0]>=image.shape[-1]-BORDER):
        state = state.copy()
        state[SUMMARY] = 0.
    return state


def batches(records,replay,seed,steps):
    rng = np.random.default_rng(seed)
    bank=defaultdict(list)
    for row in records:
        bank[row["action"]].append(row)
    corpus = tuple(sorted(bank))
    samples={a:[] for a in Action}
    for item in replay:
        x,s,y,text=item
        for a in Action:
            for i in np.flatnonzero(y==int(a)):
                samples[a].append((x[i],s[i],text[i],a))
    if not all(samples.values()) or not {Action.ADVANCE,Action.CLOSE} <= set(bank):
        raise ValueError("Keep every native action in rehearsal and the two open-jaw boundaries in the measured bank")
    for step in range(steps):
        a=corpus[step%len(corpus)]
        pair=bank[a][rng.integers(len(bank[a]))]
        synthetic = step%4 in (2,3)
        cross = (pair["x"],boundary_variant(pair["k"],rng)) if synthetic else (pair["y"],pair["j"])
        others=[]
        for k in (0,1):
            group=samples[Action((step*2+k)%len(Action))]
            others.append(group[rng.integers(len(group))])
        rows = [(pair["x"],pair["k"],pair["text"],a),(*cross,pair["text"],a),*others]
        x,s,txt,y = zip(*rows)
        yield np.stack(x),np.stack(s),list(txt),list(map(int,y)),(pair["tree"],a.name,"feature_stress" if synthetic else "measured")


def fit(root,device):
    import torch
    from lerobot.utils.constants import ACTION
    from safetensors.torch import save_file
    from task_vla_policy import flow_losses, model_for, read_episode, task_adapter_metadata
    from vla_policy import BASE_REVISION

    path = root/"plan.json"
    cfg=read(path)
    if cfg["schema"]!=SCHEMA:
        raise ValueError("Expected a frozen data comparison")
    require_hashes(cfg["inputs"])
    torch.set_num_threads(2)
    learn=[pair(item,p) for item in cfg["cases"] if item["job"]["split"]=="train" for p in item["pairs"]]
    rehearsal=[read_episode(Path(f),RESEARCH_SCHEMA,True) for f in cfg["rehearsal"]]
    init=Path(cfg["init"])
    model=model_for(device,RESEARCH_SCHEMA)
    meta=task_adapter_metadata(init)
    signed = cfg["inputs"] | fingerprints([path,Path(__file__)])
    signatures = {}
    for mode in MODES:
        folder=root/mode
        folder.mkdir(exist_ok=False)
        torch.manual_seed(cfg["seed"])
        model.restore(init)
        model.policy.train()
        optim=torch.optim.AdamW(model.weights.values(),lr=cfg["lr"],fused=model.device.type=="cuda")
        track=[]
        sampled=Counter()
        losses=[]
        for i,(x,s,text,y,receipt) in enumerate(batches(learn,rehearsal,cfg["seed"],cfg["steps"]),1):
            batch=model.batch(x,s,text)
            target=torch.as_tensor(y,device=model.device)
            batch[ACTION]=torch.nn.functional.one_hot(target,len(Action)).float().unsqueeze(1)*2.-1.
            optim.zero_grad(set_to_none=True)
            with model.autocast():
                flow,consistency=flow_losses(model.policy,batch,paired=True)
                total=flow+cfg["paired_weight"]*consistency if mode=="paired_flow" else flow
            if not torch.isfinite(total):
                raise RuntimeError("Nonfinite training outcome")
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.weights.values(),5.)
            optim.step()
            sampled[receipt]+=1
            losses.append([float(t.detach()) for t in (total,flow,consistency)])
            if i%24==0:
                entry=dict(step=i,total_flow_pair=np.mean(losses,axis=0).tolist())
                track.append(entry)
                print(json.dumps(dict(variant=mode,**entry)),flush=True)
                losses.clear()
        output=folder/"candidate_task.safetensors"
        save_file({k:v.detach().cpu().to(torch.bfloat16).contiguous() for k,v in model.weights.items()},output,
                  metadata=dict(base_revision=BASE_REVISION,view_schema=RESEARCH_SCHEMA,
                                supports_annotated_target=meta["supports_annotated_target"]))
        receipt=folder/"fit.json"
        save(receipt,dict(path=str(output),sha256=file_hash(output),mode=mode,trace=track,
                          sample_counts=[[list(k),v] for k,v in sorted(sampled.items())],rows=len(learn)))
        signatures[mode]=str(receipt)
        signed |= fingerprints([receipt,output])
    a,b = (read(Path(signatures[s]))["sample_counts"] for s in MODES)
    if a!=b:
        raise RuntimeError("Compared adapters were not trained on identical samples")
    save(root/"frozen_models.json",dict(inputs=signed,models=signatures,selection="Always report both methods and original baselines."))


def compare(model, rows, gated=False):
    from vla_policy import MIN_MARGIN, verdict

    stats=[]
    for p in rows:
        variants=(("nominal",p["x"],p["k"]),("measured",p["y"],p["j"]))
        stress = boundary_variant(p["j"],np.random.default_rng(7591+p["tree"]+int(p["action"])))
        variants += (("statistic_stress",p["y"],stress),)
        states = [border_baseline(x,s) if gated else s for _,x,s in variants]
        scores = model.scores(np.stack([x for _,x,_ in variants]),np.stack(states),[p["text"]]*len(variants))
        for (version,_,_),vec in zip(variants,scores,strict=True):
            pred, margin=verdict(vec,len(Action))
            stats.append(dict(view=version,expected=p["action"].name,action=Action(pred).name,tree=p["tree"],
                              margin=margin,passed=pred==p["action"] and margin>=MIN_MARGIN,
                              false_close=pred==Action.CLOSE and p["action"]!=Action.CLOSE and margin>=MIN_MARGIN,
                              source=p["source"],scores=vec.tolist()))
    return stats


def evaluation(root,device):
    import torch
    from task_vla_policy import model_for

    cfg=read(root/"plan.json")
    proof=read(root/"frozen_models.json")
    require_hashes(proof["inputs"])
    torch.set_num_threads(2)
    model=model_for(device,RESEARCH_SCHEMA)
    choices = {"frozen":cfg["init"],"border":cfg["init"]} | {k:read(Path(p))["path"] for k,p in proof["models"].items()}
    battery = {split:[pair(item,p) for item in cfg["cases"] if item["job"]["split"]==split for p in item["pairs"]]
               for split in ("calibration","test")}
    out={}
    with torch.no_grad():
        for name, adapter in choices.items():
            model.restore(Path(adapter))
            model.policy.eval()
            prediction = {split:compare(model,rows,gated=name=="border") for split,rows in battery.items()}
            results = {}
            for split,data in prediction.items():
                stats={}
                for variant in ("nominal","measured","statistic_stress"):
                    matching=[r for r in data if r["view"]==variant]
                    stats[variant]=dict(num=len(matching),correct=sum(r["passed"] for r in matching),
                                        correct_close=sum(r["passed"] and r["expected"]=="CLOSE" for r in matching),
                                        total_close=sum(r["expected"]=="CLOSE" for r in matching),
                                        false_close=sum(r["false_close"] for r in matching))
                results[split]=stats
            print(json.dumps(dict(variant=name,counts=results)),flush=True)
            out[name]=dict(rows=prediction,counts=results)
    signed=proof["inputs"] | fingerprints([root/"frozen_models.json",Path(__file__)])
    save(root/"comparison.json",dict(inputs=signed,variants=out,scope="Calibration and separate test-tree frames "
         "from confirmed demonstrations; synthetic feature stress is not a new physical rollout."))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","fit","evaluate"))
    for k in ("source","root","init"):
        parser.add_argument("--"+k,type=lambda v:Path(v).resolve(),required=k=="root")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a=parser.parse_args()
    if a.command=="freeze":
        freeze(a.source,a.init,a.root)
    elif a.command=="fit":
        fit(a.root,a.device)
    else:
        evaluation(a.root,a.device)
