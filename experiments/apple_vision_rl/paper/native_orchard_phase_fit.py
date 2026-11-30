"""Compare equal-budget SmolVLA flow and bottleneck-margin adaptation on original fruit."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np

from task_vla_wire import Action, SCHEMA as STATE_SCHEMA
from . import native_orchard_phase_capture as capture, native_orchard_transfer as native
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "original-orchard-phase-crossing-adaptation-v163"
MODES = ("matched_flow","paired_bottleneck")
MARGIN, PAIR_WEIGHT, LR = .6,.55,2e-5
STEPS, SEED = 64,8335
PHASES = (int(Action.ADVANCE),int(Action.CLOSE))


def inspect_episode(path):
    with np.load(path,allow_pickle=False) as row:
        selected = str(row["selected"].item())
        actions = [int(a) for a in row["actions"]]
    if selected not in capture.FRUITS:
        raise ValueError("Only original apples 5 and 7 can supply fitting or model selection labels")
    return selected,actions


def schedule(legacy, live, steps=STEPS, seed=SEED):
    possible, pairs = defaultdict(list), defaultdict(list)
    for row in legacy:
        for i,action in enumerate(row["actions"]):
            possible[action].append([row["path"],i])
    if set(possible) != set(Action):
        raise ValueError("All original VLA action types must be available for legacy rehearsal")
    for row in live:
        k = row["step"]
        if tuple(row["actions"][k:k+2]) != PHASES:
            raise ValueError("Do not supervise opposite phases from the same unverified wrist moment")
        pairs[row["fruit"]].append(row)
    if set(pairs) != set(capture.FRUITS):
        raise ValueError("Need verified training examples from both original identities")
    rng = np.random.default_rng(seed)
    for i in range(steps):
        actions = [(4*i+j)%len(Action) for j in range(4)]
        samples = [possible[a][rng.integers(len(possible[a]))] for a in actions]
        paired = i%2==0
        if paired:
            # Alternate identities; a repeated park cannot dominate a less common fruit.
            bank = pairs[capture.FRUITS[(i//2)%len(capture.FRUITS)]]
            row = bank[rng.integers(len(bank))]
            samples[:2] = [[row["path"],row["step"]+j] for j in (0,1)]
            actions[:2] = PHASES
        yield dict(step=i+1,paired=paired,indices=samples,labels=actions)


def freeze(bank, root):
    receipt = bank/"verified_pair_bank.json"
    protocol = bank/"protocol.json"
    proof, spec = read(receipt),read(protocol)
    if proof["schema"] != capture.SCHEMA or spec["schema"] != capture.SCHEMA or (
            [r["job"] for r in proof["cases"]] != spec["jobs"]):
        raise ValueError("Preserve all registered V162 captures, including physical vetoes")
    require_hashes(proof["inputs"])
    adapter = Path(spec["adapter"])
    metadata = adapter.parent/"adaptation.json"
    parent = read(metadata)
    if parent["view_schema"] != STATE_SCHEMA or parent["min_margin"] != .12:
        raise ValueError("Keep the frozen original input schema and phase margin")
    archived = {}
    for split in ("train","holdout"):
        archived[split] = [dict(path=str(native.REPO/p),fruit=f,actions=labels)
                           for p in parent[split] for f,labels in [inspect_episode(native.REPO/p)]]
    observed = []
    for r in proof["cases"]:
        row = dict(job=r["job"],status=r["status"],error=r["error"])
        if r["status"] == "verified":
            before,after = r["measurements"]
            capture.verify_stroke(before,after)
            path = Path(r["data"])
            f,actions = inspect_episode(path)
            i = before["step"]
            if f != r["job"]["case"]["target"] or str(path) not in r["inputs"] or tuple(actions[i:i+2]) != PHASES:
                raise ValueError("Pair labels must agree with the physically verified capture")
            row.update(path=str(path), fruit=f,actions=actions,step=i)
        observed.append(row)
    learn = [r for r in observed if r["status"]=="verified" and r["job"]["split"]=="train"]
    validate = [r for r in observed if r["job"]["split"]=="park_validation"]
    if len({r["job"]["case"]["id"] for r in learn}) < 3:
        raise ValueError("Need verified fresh training on at least three distinct original parks")
    sequence = list(schedule(archived["train"],learn))
    paths = [root/n for n in ("schedule.json","plan.json")]
    root.mkdir(parents=True,exist_ok=False)
    save(paths[0],sequence)
    pkg = Path(__file__).resolve().parents[1]
    locked = proof["inputs"] | fingerprints([receipt,protocol,adapter,metadata,paths[0],Path(__file__),
           pkg/"task_vla_policy.py",pkg/"vla_policy.py",pkg/"task_vla_wire.py",
           *(Path(r["path"]) for group in archived.values() for r in group)])
    save(paths[1],dict(schema=SCHEMA,inputs=locked,init=str(adapter),legacy=archived,learn=learn,
         validation=validate,steps=STEPS,seed=SEED,lr=LR,pair_margin=MARGIN,pair_weight=PAIR_WEIGHT,modes=MODES,
         scope="No target-6 diagnostic data are read during fitting or candidate selection. Same original data and "
               "native action contract per update, same shared noise, differing only in the paired auxiliary objective."))
    save(root/"seal.json",dict(inputs=fingerprints([paths[1]])))
    print(json.dumps(dict(train_stations=len(learn),validation_registered=len(validate),steps=STEPS)),flush=True)


def plan(root):
    require_hashes(read(root/"seal.json")["inputs"])
    cfg = read(root/"plan.json")
    if cfg["schema"] != SCHEMA or cfg["modes"] != list(MODES):
        raise ValueError("Training registration changed")
    require_hashes(cfg["inputs"])
    return cfg


def pair_loss(decoded, labels, m):
    import torch

    wins = decoded.gather(1,labels[:,None]).squeeze(1)
    other = decoded.masked_fill(torch.nn.functional.one_hot(labels,len(Action)).bool(),float("-inf")).amax(dim=1)
    scores = wins-other
    # One very confident endpoint cannot compensate for an early CLOSE at the other endpoint.
    weak = -torch.logsumexp(-10.*scores,dim=0)/10.
    return torch.nn.functional.softplus(5.*(m-weak))/5.


def flow_and_pair(policy, batch, target, margin):
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    images,masks = policy.prepare_images(batch)
    args = (images,masks,batch[OBS_LANGUAGE_TOKENS],batch[OBS_LANGUAGE_ATTENTION_MASK],
            policy.prepare_state(batch),policy.prepare_action(batch))
    net, actions = policy.model,args[-1]
    noise,times = net.sample_noise(actions.shape,actions.device), net.sample_time(len(actions),actions.device)
    noise[1] = noise[0]
    times[:2] = 1.
    seen = []
    hook = net.action_out_proj.register_forward_hook(lambda _,inputs,value: seen.append(value))
    try:
        flow = net(*args,noise=noise,time=times)[:,:,:len(Action)].mean()
    finally:
        hook.remove()
    pred, = seen
    estimate = (noise[:2,0,:len(Action)]-pred[:2,0,:len(Action)]).float()
    return flow,pair_loss(estimate,target[:2],margin)


def fit(root, device):
    import torch
    from lerobot.utils.constants import ACTION
    from safetensors.torch import save_file
    from task_vla_policy import flow_losses, model_for, read_episode
    from vla_policy import BASE_REVISION

    cfg = plan(root)
    batches = read(root/"schedule.json")
    if batches != list(schedule(cfg["legacy"]["train"],cfg["learn"],cfg["steps"],cfg["seed"])):
        raise ValueError("Matched training rows changed")
    data = {r["path"]:read_episode(Path(r["path"]),STATE_SCHEMA) for r in cfg["legacy"]["train"]+cfg["learn"]}
    torch.set_num_threads(2)
    model = model_for(device,STATE_SCHEMA)
    artifacts = {}
    for mode in MODES:
        torch.manual_seed(cfg["seed"])
        model.restore(Path(cfg["init"]))
        model.policy.train()
        opt = torch.optim.AdamW(model.weights.values(),lr=cfg["lr"],fused=model.device.type=="cuda")
        summary, stats, exposures, start = [], [], Counter(),time.monotonic()
        for b in batches:
            x,s,a,t = zip(*[(data[p][0][i],data[p][1][i],int(data[p][2][i]),data[p][3][i])
                             for p,i in b["indices"]],strict=True)
            if list(a) != b["labels"]:
                raise ValueError("Scheduled labels do not match the fitted observations")
            ys = torch.as_tensor(a,dtype=torch.long,device=model.device)
            batch = model.batch(np.stack(x),np.stack(s),list(t))
            batch[ACTION] = torch.nn.functional.one_hot(ys,len(Action)).float().unsqueeze(1)*2.-1.
            opt.zero_grad(set_to_none=True)
            with model.autocast():
                base,aux = (flow_and_pair(model.policy,batch,ys,cfg["pair_margin"]) if b["paired"]
                            else flow_losses(model.policy,batch,False))
                loss = base+cfg["pair_weight"]*aux if mode=="paired_bottleneck" else base
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite original-orchard adaptation")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.weights.values(),5.)
            opt.step()
            stats.append((float(base.detach()),float(aux.detach()) if b["paired"] else None))
            exposures.update((p,Action(a[k]).name) for k,(p,_) in enumerate(b["indices"]))
            if b["step"]%16==0:
                mark = dict(step=b["step"],flow=float(np.mean([x for x,_ in stats])),
                            boundary=float(np.mean([y for _,y in stats if y is not None])),wall_sec=time.monotonic()-start)
                summary.append(mark)
                stats.clear()
                print(json.dumps(dict(mode=mode,**mark)),flush=True)
        adapter = root/(mode+".safetensors")
        save_file({k:v.detach().to(device="cpu",dtype=torch.bfloat16).contiguous() for k,v in model.weights.items()},
                  adapter,metadata=dict(base_revision=BASE_REVISION,view_schema=STATE_SCHEMA,
                                        supports_annotated_target="false"))
        meta = root/(mode+".json")
        save(meta,dict(mode=mode,optimizer_steps=cfg["steps"],exposures=[[list(k),v] for k,v in sorted(exposures.items())],
                       inputs=fingerprints([adapter]),adapter=str(adapter),trace=summary))
        artifacts[mode] = str(meta)
    files = [root/"plan.json",root/"seal.json",*(Path(p) for p in artifacts.values())]
    if read(Path(artifacts[MODES[0]]))["exposures"] != read(Path(artifacts[MODES[1]]))["exposures"]:
        raise ValueError("Both optimizer runs must see the same count of each exact sample")
    signed = fingerprints(files)
    for p in artifacts.values():
        signed |= read(Path(p))["inputs"]
    save(root/"frozen_models.json",dict(inputs=signed,roles=artifacts))


def evaluate(root, device):
    import torch
    from task_vla_policy import model_for, read_episode
    from vla_policy import MIN_MARGIN, verdict

    cfg, tickets = plan(root),read(root/"frozen_models.json")
    require_hashes(tickets["inputs"])
    variants = dict(frozen=cfg["init"]) | {role:read(Path(p))["adapter"] for role,p in tickets["roles"].items()}
    records = [("new_park",r) for r in cfg["validation"]] + [("legacy_regression",r) for r in cfg["legacy"]["holdout"]]
    tests = [(g,r,read_episode(Path(r["path"]),STATE_SCHEMA) if "path" in r else None) for g,r in records]
    torch.set_num_threads(2)
    model = model_for(device,STATE_SCHEMA)
    runs, summaries = {},{}
    for name,adapter in variants.items():
        model.restore(Path(adapter))
        results = []
        for group,row,episode in tests:
            predictions = []
            if episode is not None:
                x,s,labels,cmd = episode
                for i in range(0,len(labels),4):
                    matrix = model.scores(x[i:i+4],s[i:i+4],cmd[i:i+4])
                    for j,(scores,true) in enumerate(zip(matrix,labels[i:i+4],strict=True),start=i):
                        action,margin = verdict(scores,len(Action))
                        predictions.append(dict(step=j,expected=Action(int(true)).name,action=Action(action).name,
                                margin=margin,accepted=margin>=MIN_MARGIN,correct=margin>=MIN_MARGIN and action==int(true),
                                signed_adv_close=float(scores[Action.ADVANCE]-scores[Action.CLOSE])))
            phases = predictions[row["step"]:row["step"]+2] if "step" in row else []
            results.append(dict(group=group,case=row,actions=predictions,pair_pass=bool(phases) and
                                all(r["correct"] for r in phases)))
        new = [r for r in results if r["group"]=="new_park"]
        legacy = [p for r in results if r["group"]=="legacy_regression" for p in r["actions"]]
        s = dict(registered=len(new),scoreable=sum(bool(r["actions"]) for r in new),pair_pass=sum(r["pair_pass"] for r in new),
                 full_task_pass=sum(bool(r["actions"]) and all(p["correct"] for p in r["actions"]) for r in new),
                 legacy_correct=sum(r["correct"] for r in legacy),legacy_total=len(legacy))
        runs[name],summaries[name] = results,s
        print(json.dumps(dict(mode=name,**s)),flush=True)
    ref = summaries["frozen"]
    passed = [role for role in MODES if summaries[role]["scoreable"]>=2 and
              summaries[role]["pair_pass"]>ref["pair_pass"] and summaries[role]["legacy_correct"]>=ref["legacy_correct"]]
    selected = max(passed,key=lambda role:(summaries[role]["pair_pass"],summaries[role]["full_task_pass"],
                   summaries[role]["legacy_correct"],role==MODES[0]),default=None)
    result = root/"verified_phase_fit.json"
    save(result,dict(schema=SCHEMA,runs=runs,summary=summaries,selected=selected,variants=variants,
                     inputs=tickets["inputs"] | cfg["inputs"],
                     scope="Pose-held-out labels on known fruit 5/7; adaptation choice frozen here, before "
                           "any held-out fruit-6 data are read. Later replay cannot select or update checkpoints."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","fit","evaluate"))
    parser.add_argument("--root",type=lambda s:Path(s).resolve(),required=True)
    parser.add_argument("--bank",type=lambda s:Path(s).resolve())
    parser.add_argument("--device",default="cuda")
    a = parser.parse_args()
    if a.mode=="freeze":
        freeze(a.bank,a.root)
    elif a.mode=="fit":
        fit(a.root,a.device)
    else:
        evaluate(a.root,a.device)
