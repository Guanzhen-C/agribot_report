"""Compare paired advance/close supervision against a matched VLA action fit."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


def exposure_schedule(demos, actions, advance, close, seed, steps):
    rng = np.random.default_rng(seed)
    buckets = [[] for _ in range(actions)]
    pairs = []
    for i,labels in enumerate(demos):
        for j,label in enumerate(labels):
            buckets[int(label)].append((i,j))
        before,after = np.flatnonzero(labels==advance),np.flatnonzero(labels==close)
        if len(before)==len(after)==1 and before[0]<after[0]:
            pairs.append([(i,int(before[0])),(i,int(after[0]))])
    if not pairs or not all(buckets):
        raise ValueError("Require complete whole-task labels and genuine within-episode advance/close pairs")
    for step in range(steps):
        paired = step%3==0
        if paired:
            indices = pairs[int(rng.integers(len(pairs)))]
        else:
            groups = [buckets[(step*2+i)%actions] for i in range(2)]
            indices = [g[int(rng.integers(len(g)))] for g in groups]
        yield dict(step=step+1,paired=paired,indices=indices)


def paired_loss(policy, batch, labels, paired, weight, action_dim, advance, close):
    import torch
    import torch.nn.functional as F
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    images,masks = policy.prepare_images(batch)
    state,actions = policy.prepare_state(batch),policy.prepare_action(batch)
    net = policy.model
    noise,t = net.sample_noise(actions.shape,actions.device),net.sample_time(len(actions),actions.device)
    if paired:
        noise[1] = noise[0]
        t[:] = .79+.20*t[0]
    prediction = []
    hook = net.action_out_proj.register_forward_hook(lambda _, args, value:prediction.append(value)) if paired and weight else None
    try:
        losses = net(images,masks,batch[OBS_LANGUAGE_TOKENS],batch[OBS_LANGUAGE_ATTENTION_MASK],
                     state,actions,noise=noise,time=t)
    finally:
        if hook is not None:
            hook.remove()
    pure = losses[:,:,:action_dim].mean()
    if not prediction:
        return pure,pure.new_zeros(())
    fraction = t[:,None,None]
    decoded = fraction*noise+(1.-fraction)*actions-fraction*prediction[0]
    difference = (decoded[:,:,advance]-decoded[:,:,close]).mean(dim=1)
    direction = torch.where(labels==advance,1.,-1.)
    separation = F.relu(.65-direction*difference).mean()
    return pure+weight*separation,separation


def train(protocol, out, steps):
    import torch
    from lerobot.utils.constants import ACTION
    from safetensors.torch import save_file
    from task_vla_policy import (Action, SEED, evaluate, model_for, read_episode,
                                 task_adapter_schema)
    from vla_policy import BASE_REVISION

    spec = read(protocol)
    require_hashes(spec["inputs"])
    groups = spec["groups"]
    domains = [{r["tree"] for r in groups[k]} for k in ("train","validation","test")]
    if (not all(domains) or domains[0]&domains[1] or domains[0]&domains[2] or domains[1]&domains[2] or
            not any(r["source"]=="complete_23_point_route" for r in groups["train"])):
        raise ValueError("Require verified new route data and disjoint tree cohorts")
    initial = Path(spec["init"])
    schema = task_adapter_schema(initial)
    bank = {k:[(r["path"],read_episode(Path(r["path"]),schema,True)) for r in records]
            for k,records in groups.items()}
    demos = [row[1] for row in bank["train"]]
    schedule = list(exposure_schedule([d[2] for d in demos],len(Action),int(Action.ADVANCE),int(Action.CLOSE),SEED,steps))
    out.mkdir(parents=True,exist_ok=False)
    data = out/"protocol.json"
    weights = {"matched_flow":0.,"paired_advance_close":.35}
    save(data,dict(steps=steps,schedule=schedule,weights=weights,lr=.00008,
        inputs=fingerprints([protocol,Path(__file__),initial]),source_protocol=str(protocol),
        scope="Matched fixed-step training. Only the physical advance/close separation loss differs. No deployment."))
    torch.set_num_threads(2)
    actor = model_for("cuda",schema)
    checkpoints,history,results = {},{},{}

    def score():
        actor.policy.eval()
        metrics = {}
        for k in ("validation","test"):
            torch.manual_seed(SEED)
            measured = evaluate(actor,bank[k])
            metrics[k] = dict(correct=sum(e["correct"] for e in measured),total=sum(e["total"] for e in measured),
                              episodes_complete=sum(e["correct"]==e["total"] for e in measured),episodes=measured)
        return metrics

    actor.restore(initial,view_schema=schema)
    results["initial"] = score()
    for role,weight in weights.items():
        torch.manual_seed(SEED)
        actor.restore(initial,view_schema=schema)
        actor.policy.train()
        optimizer = torch.optim.AdamW(actor.weights.values(),lr=.00008,fused=True)
        metrics,started = [],time.monotonic()
        for unit in schedule:
            sites = unit["indices"]
            images,state,actions,instructions = zip(*[(demos[i][0][j],demos[i][1][j],int(demos[i][2][j]),demos[i][3][j])
                                                      for i,j in sites],strict=True)
            batch = actor.batch(np.stack(images),np.stack(state),list(instructions))
            labels = torch.as_tensor(actions,device=actor.device)
            batch[ACTION] = torch.nn.functional.one_hot(labels,len(Action)).float().unsqueeze(1)*2.-1.
            optimizer.zero_grad(set_to_none=True)
            with actor.autocast():
                loss,margin = paired_loss(actor.policy,batch,labels,unit["paired"],weight,len(Action),
                                         int(Action.ADVANCE),int(Action.CLOSE))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite paired-action fit")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.weights.values(),5.)
            optimizer.step()
            if unit["step"]%64==0 or unit["step"]==steps:
                row = dict(step=unit["step"],loss=float(loss.detach()),margin=float(margin.detach()),
                           elapsed_sec=time.monotonic()-started)
                print(json.dumps(dict(role=role,**row)),flush=True)
                metrics.append(row)
        candidate = out/(role+".safetensors")
        save_file({key:v.detach().to(device="cpu",dtype=torch.bfloat16).contiguous() for key,v in actor.weights.items()},
                  candidate,metadata=dict(base_revision=BASE_REVISION,view_schema=schema,
                      supports_annotated_target="true",checkpoint_scope="simulation_research_candidate"))
        checkpoints[role],history[role] = str(candidate),metrics
        actor.restore(candidate,view_schema=schema)
        results[role] = score()
        save(out/(role+"_evaluations.json"),results[role])
    save(out/"paired_transition_results.json",dict(checkpoints=checkpoints,results=results,training=history,
         inputs=fingerprints([data,*map(Path,checkpoints.values())]),
         scope="Offline original orchard action results only. Research checkpoints, not a field or live validation release."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=512)
    options = parser.parse_args()
    if options.steps<64:
        parser.error("Use at least 64 optimization steps")
    train(options.protocol.resolve(),options.output.resolve(),options.steps)
