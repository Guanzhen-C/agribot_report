"""Fit matched static, travel-only, and registered wrist-history VLA checkpoints."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from task_vla_wire import Action, GripFeedback, STATE_DIMS
from . import native_orchard_phase_capture as capture, native_orchard_phase_fit as old_fit
from . import native_orchard_progress as feature, native_orchard_progress_probe as probe
from . import native_orchard_raw_progress as raw
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "native-orchard-matched-history-fit-v169"
MODES = ("static","measured_axis","axis_and_depth")
STEPS, SEED = 96,41821
LR, PAIR_MARGIN, PAIR_WEIGHT = 2e-5,.6,.4


def augment(states, extra, mode):
    x = np.array(extra,dtype=np.float32,copy=True)
    if mode not in MODES:
        raise ValueError(f"Unexpected feedback ablation: {mode}")
    if mode=="static":
        x.fill(0.)
    elif mode=="measured_axis":
        x[...,1:] = 0.
    return np.concatenate((states,x),axis=-1)


def new_samples(urdf, row):
    history = feature.History(urdf)
    answers = []
    measured = probe.certify(row["frames"])
    if not np.allclose(measured,row["measured_progress_m"],rtol=0,atol=1e-8):
        raise ValueError("The real frame sequence does not reproduce the certified physical approach")
    for i,k in enumerate(row["frames"]):
        with (np.load(k["path"],allow_pickle=False) as envelope,
              np.load(k["depth"],allow_pickle=False) as observed):
            x,state,text = envelope["views"],envelope["state"],str(envelope["instruction"].item())
            if int(observed["stamp_ns"])!=k["wrist_ns"] or np.any(state[21:]!=0.):
                raise ValueError("Require original matched depth before a physical close")
            f = history.frame(x,state,observed["depth_m"])
            if i==0:
                history.anchor = f
            encoded,m = history.measure(f,use_depth=True)
            if not m["active"] or abs(m["axis_travel_m"]-measured[i])>.003:
                raise ValueError("Measured travel does not match the verified physical motion")
            action = Action.CLOSE if i==len(probe.FRAME_ROLES)-1 else Action.ADVANCE
            answers.append(dict(image=x,state=GripFeedback().encode(state),command=text,action=int(action),
                                extra=encoded,witness=m,frame=k["role"]))
    return answers


def schedule(legacy, train, steps=STEPS, seed=SEED):
    pool, groups = defaultdict(list),defaultdict(list)
    for i,r in enumerate(legacy):
        for k,a in enumerate(r["actions"]):
            pool[a].append([i,k])
    for i,r in enumerate(train,start=len(legacy)):
        groups[r["job"]["case"]["target"]].append(i)
    if set(groups)!=set(capture.FRUITS) or set(pool)!=set(Action):
        raise ValueError("Keep both original targets and the full VLA activity")
    rng = np.random.default_rng(seed)
    for i in range(steps):
        cohort = [(i*4+j)%len(Action) for j in range(4)]
        selected = [pool[j][rng.integers(len(pool[j]))] for j in cohort]
        pair = i%2==0
        if pair:
            choices = groups[capture.FRUITS[(i//2)%2]]
            case = choices[rng.integers(len(choices))]
            selected[:2] = [[case,(i//4)%3],[case,3]]
            cohort[:2] = [int(Action.ADVANCE),int(Action.CLOSE)]
        yield dict(step=i+1,paired=pair,samples=selected,actions=cohort)


def freeze(bank, out):
    record = bank/"verified_raw_progress.json"
    proof = read(record)
    if proof["schema"]!=raw.SCHEMA:
        raise ValueError("Fit only on qualified full-depth captures from the installed orchard")
    require_hashes(proof["inputs"])
    parent, fit = Path(proof["fit"]),old_fit.plan(Path(proof["fit"]))
    if any(r["job"]["case"]["target"] not in capture.FRUITS for r in proof["rows"]):
        raise ValueError("Do not take target-6 labels or selection data")
    latent = {"train":[r for r in proof["rows"] if r["split"]=="train" and r["verified"]],
              "validation":[r for r in proof["rows"] if r["split"]=="validation"]}
    if len(latent["train"])<3:
        raise ValueError("Require verified full-depth training from distinct physical poses")
    urdf = Path(proof["source"])/"vehicle.urdf"
    trace = {}
    for row in [*latent["train"],*latent["validation"]]:
        if row["verified"]:
            samples = new_samples(urdf,row)
            trace[row["job"]["id"]] = [s["witness"] for s in samples]
    if not any(c[-1]["matched"]>0 for c in trace.values()):
        raise ValueError("The full-depth pair witnesses must add real temporal information")
    batches = list(schedule(fit["legacy"]["train"],latent["train"]))
    out.mkdir(parents=True,exist_ok=False)
    save(out/"schedule.json",batches)
    save(out/"motion_witnesses.json",trace)
    lock = proof["inputs"]|fit["inputs"]|fingerprints([record,urdf,parent/"plan.json",Path(__file__),Path(feature.__file__),
        out/"schedule.json",out/"motion_witnesses.json"])
    plan = out/"plan.json"
    save(plan,dict(schema=SCHEMA,init=fit["init"],urdf=str(urdf),inputs=lock,modes=MODES,legacy=fit["legacy"],
               **latent,steps=STEPS,seed=SEED,lr=LR,
               scope="Fixed model, observations, labels, order, loss, and number of updates. Only the measured "
                     "progress and pose-registered depth evidence channels are ablated."))
    save(out/"seal.json",dict(inputs=fingerprints([plan])))
    print(json.dumps(dict(train=len(latent["train"]),validation=len(latent["validation"]),steps=STEPS)),flush=True)


def plan(root):
    require_hashes(read(root/"seal.json")["inputs"])
    k = read(root/"plan.json")
    if k["schema"]!=SCHEMA or k["modes"]!=list(MODES):
        raise ValueError("Unexpected matched history fit")
    require_hashes(k["inputs"])
    return k


def model_for(device):
    from task_vla_policy import model_for as build

    with patch.dict(STATE_DIMS,{feature.SCHEMA:feature.STATE_SIZE}):
        return build(device,feature.SCHEMA)


def historical(row):
    from task_vla_policy import read_episode

    views,states,labels,text = read_episode(Path(row["path"]),feature.BASE_SCHEMA)
    return [dict(image=x,state=s,command=t,action=int(y),extra=np.zeros(3,dtype=np.float32))
            for x,s,y,t in zip(views,states,labels,text,strict=True)]


def fit(root, device):
    import torch
    from lerobot.utils.constants import ACTION
    from safetensors.torch import save_file
    from task_vla_policy import flow_losses
    from vla_policy import BASE_REVISION

    cfg = plan(root)
    replay = read(root/"schedule.json")
    if replay!=list(schedule(cfg["legacy"]["train"],cfg["train"],cfg["steps"],cfg["seed"])):
        raise ValueError("The alternative policies must see the same data schedule")
    episodes = [historical(r) for r in cfg["legacy"]["train"]]+[new_samples(cfg["urdf"],r) for r in cfg["train"]]
    torch.set_num_threads(2)
    model = model_for(device)
    receipts, counters = {},[]
    for role in MODES:
        torch.manual_seed(cfg["seed"])
        model.restore(Path(cfg["init"]),view_schema=feature.BASE_SCHEMA)
        model.policy.train()
        optimizer = torch.optim.AdamW(model.weights.values(),lr=cfg["lr"],fused=model.device.type=="cuda")
        seen,losses,started = Counter(),[],time.monotonic()
        for batch in replay:
            data = [episodes[i][j] for i,j in batch["samples"]]
            actions = [d["action"] for d in data]
            if actions!=batch["actions"]:
                raise ValueError("Batch targets do not match the measured actions")
            state = augment(np.stack([d["state"] for d in data]),np.stack([d["extra"] for d in data]),role)
            x = model.batch(np.stack([d["image"] for d in data]),state,[d["command"] for d in data])
            y = torch.as_tensor(actions,dtype=torch.long,device=model.device)
            x[ACTION] = torch.nn.functional.one_hot(y,len(Action)).float().unsqueeze(1)*2.-1.
            optimizer.zero_grad(set_to_none=True)
            with model.autocast():
                a,b = (old_fit.flow_and_pair(model.policy,x,y,PAIR_MARGIN) if batch["paired"] else
                       flow_losses(model.policy,x,False))
                loss = a+PAIR_WEIGHT*b
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite progress adaptation loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.weights.values(),5.)
            optimizer.step()
            seen.update(tuple(z) for z in batch["samples"])
            if batch["step"]%24==0:
                entry = dict(step=batch["step"],flow=float(a.detach()),wall_sec=time.monotonic()-started)
                losses.append(entry)
                print(json.dumps(dict(mode=role,**entry)),flush=True)
        output = root/(role+".safetensors")
        save_file({k:v.detach().to(device="cpu",dtype=torch.bfloat16).contiguous() for k,v in model.weights.items()},
                  output,metadata=dict(base_revision=BASE_REVISION,view_schema=feature.SCHEMA,history_mode=role,
                                       supports_annotated_target="false"))
        receipts[role] = dict(adapter=str(output),log=losses,inputs=fingerprints([output]),
                              samples=[[list(k),v] for k,v in sorted(seen.items())])
        counters.append(seen)
    if not all(c==counters[0] for c in counters):
        raise ValueError("Sample exposure differs between matched forward passes")
    fingerprints_ = fingerprints([root/"plan.json",root/"seal.json"])
    for row in receipts.values():
        fingerprints_ |= row["inputs"]
    save(root/"frozen_history_models.json",dict(inputs=fingerprints_,models=receipts))


def evaluate(root, device):
    import torch
    from vla_policy import MIN_MARGIN, verdict

    cfg = plan(root)
    store = root/"frozen_history_models.json"
    proof = read(store)
    require_hashes(proof["inputs"])
    torch.set_num_threads(2)
    model = model_for(device)
    records = [(r,new_samples(cfg["urdf"],r) if r["verified"] else []) for r in cfg["validation"]]
    unchanged = [e for r in cfg["legacy"]["holdout"] for e in historical(r)]
    results,summary = {},{}

    def scores(data,mode):
        rows = []
        for n in range(0,len(data),4):
            b = data[n:n+4]
            state = augment(np.stack([e["state"] for e in b]),np.stack([e["extra"] for e in b]),mode)
            vectors = model.scores(np.stack([e["image"] for e in b]),state,[e["command"] for e in b])
            for e,v in zip(b,vectors,strict=True):
                a,m = verdict(v,len(Action))
                rows.append(dict(expected=Action(e["action"]).name,choice=Action(a).name,
                           margin=m,passed=m>=MIN_MARGIN and a==e["action"],
                           advance_minus_close=float(v[Action.ADVANCE]-v[Action.CLOSE]),
                           frame=e.get("frame")))
        return rows

    baseline_pass = 0
    for role in MODES:
        meta = proof["models"][role]
        model.restore(Path(meta["adapter"]))
        rows,preclose = [],0
        for case,data in records:
            observed = scores(data,role)
            oracle = [feature.geometric_baseline(e["witness"]) for e in data]
            if role==MODES[0]:
                baseline_pass += sum(x==Action(e["action"]).name for x,e in zip(oracle,data,strict=True))
            preclose += sum(r["expected"]=="ADVANCE" and r["choice"]=="CLOSE" and r["margin"]>=MIN_MARGIN for r in observed)
            rows.append(dict(job=case["job"],verified_source=case["verified"],error=case["error"],
                             scores=observed,deterministic_motion=oracle))
        keep = scores(unchanged,role)
        all_pre = [x for row in rows for x in row["scores"]]
        s = dict(physical_cases=sum(r["verified_source"] for r in rows),total=len(all_pre),
                 phase_pass=sum(x["passed"] for x in all_pre),early_close_requests=preclose,
                 preserve_actions=sum(x["passed"] for x in keep),legacy_total=len(keep))
        results[role],summary[role] = dict(physical=rows,legacy=keep),s
        print(json.dumps(dict(mode=role,**s)),flush=True)
    candidate = summary["axis_and_depth"]
    permitted = (candidate["physical_cases"]>=2 and candidate["phase_pass"]==candidate["total"] and
                  candidate["preserve_actions"]==candidate["legacy_total"] and not candidate["early_close_requests"])
    verdict_path = root/"verified_history_fit.json"
    save(verdict_path,dict(schema=SCHEMA,inputs=cfg["inputs"]|proof["inputs"]|fingerprints([store]),
         data=results,summary=summary,deterministic_motion_pass=baseline_pass,
         selected=proof["models"]["axis_and_depth"]["adapter"] if permitted else None,
         scope="Two-channel full-route diagnostic may run when all registered physical phase checks and the "
               "original regression pass. Do not interpret a tie against the motion-only control as learning gain."))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("freeze","fit","evaluate"))
    for k in ("root","bank"):
        p.add_argument("--"+k,type=lambda n:Path(n).resolve(),required=k=="root")
    p.add_argument("--device",default="cuda")
    a = p.parse_args()
    if a.mode=="freeze":
        freeze(a.bank,a.root)
    elif a.mode=="fit":
        fit(a.root,a.device)
    else:
        evaluate(a.root,a.device)
