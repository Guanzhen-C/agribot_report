"""Return-aware fitted Q on a checked joint-space transition graph."""

import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import joint_stem_value as joint
from . import reprojected_wrist_value as projected
from . import wrist_view_q as wrist
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_stations import read, save
from .mechanical_view_graph import HOME, SCHEMA as GRAPH, outgoing, planned_edges


SCHEMA = "return-aware-wrist-view-fitted-q-v1"
WIDTH = wrist.WIDTH+4
MOVE_REWARD = .035
TIME_WEIGHT = .055


def source(history):
    return history[-1] if history else HOME


def terminal_cost(edges, history):
    return edges[history[-1],HOME]["duration_s"] if history else 0.


def legal_actions(edges, history):
    return outgoing(edges,source(history),history)


def features(e, h, a, edges, visual):
    current, back = (edges[p] for p in ((source(h),a),(a,HOME)))
    durations = [current["duration_s"],current["path_l1_rad"],back["duration_s"],back["path_l1_rad"]]
    if not np.isfinite(durations).all() or min(durations)<0.:
        raise ValueError("Expected nonnegative, finite planned-motion cost")
    return np.concatenate([wrist.features(e,h,a,visual),np.asarray(durations,np.float32)*.25])


def evidence_score(e, h, labels):
    result = wrist.result(e,h)
    if result=="wrong":
        return -1.,result
    if result=="correct":
        strong = all(r["strong"] for r in joint.quality(e,h,labels))
        return (1. if strong else joint.PARTIAL_REWARD),result
    return 0.,result


def transition_graph(cases, graphs, labels):
    layers = defaultdict(list)
    for e in cases:
        edges = graphs[e.tree]
        frontier = [()]
        for horizon in range(wrist.HORIZON,0,-1):
            reachable = []
            for h in frontier:
                for a in legal_actions(edges,h):
                    after = h+(a,)
                    observed,res = evidence_score(e,after,labels)
                    done = res!="seek" or horizon==1 or not legal_actions(edges,after)
                    duration = edges[source(h),a]["duration_s"]
                    reward = observed-MOVE_REWARD-TIME_WEIGHT*(duration+(terminal_cost(edges,after) if done else 0.))
                    layers[horizon].append((e,h,a,after,reward,done))
                    if not done:
                        reachable.append(after)
            frontier = reachable
    return layers


def network():
    return nn.Sequential(nn.Linear(WIDTH,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))


def fit(layers, graphs, seed, visual):
    models, loss_log = {}, []
    for remaining in range(1,wrist.HORIZON+1):
        rows = layers[remaining]
        torch.manual_seed(seed+remaining)
        model = network()
        if rows:
            x = torch.from_numpy(np.stack([features(e,h,a,graphs[e.tree],visual) for e,h,a,_,_,_ in rows]))
            y = np.asarray([r[4] for r in rows],np.float32)
            follow, offsets = [], []
            for i,(e,_,_,h,_,done) in enumerate(rows):
                if done:
                    continue
                edges = graphs[e.tree]
                options = [features(e,h,a,edges,visual) for a in legal_actions(edges,h)]
                offsets.append((i,len(follow),len(options)))
                follow.extend(options)
            if follow:
                with torch.no_grad():
                    value = models[remaining-1](torch.from_numpy(np.stack(follow))).squeeze(1).clamp(-2.,1.).numpy()
                for i,start,count in offsets:
                    y[i] += wrist.DISCOUNT*value[start:start+count].max()
            labels = torch.from_numpy(y)
            opt = torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.015)
            for _ in range(130):
                opt.zero_grad(set_to_none=True)
                loss = F.smooth_l1_loss(model(x).squeeze(1),labels,beta=.18)
                if not torch.isfinite(loss):
                    raise RuntimeError("Graph Q fit became nonfinite")
                loss.backward()
                opt.step()
            loss_log.append(dict(remaining=remaining,transitions=len(rows),loss=float(loss.detach())))
        else:
            for parameter in model.parameters():
                nn.init.zeros_(parameter)
            loss_log.append(dict(remaining=remaining,transitions=0,loss=None))
        models[remaining] = model.eval()
    return models,loss_log


@torch.no_grad()
def choose(models, e, h, edges, actions, visual):
    x = torch.from_numpy(np.stack([features(e,h,a,edges,visual) for a in actions]))
    return actions[int(models[wrist.HORIZON-len(h)](x).squeeze(1).argmax())]


def load_models(path, *, legacy=False):
    result = {}
    with np.load(path,allow_pickle=False) as weights:
        if (weights["schema"].item()!=(projected.SCHEMA if legacy else SCHEMA) or
                not np.array_equal(weights["actions"],wrist.HYPOTHESES)):
            raise ValueError("Model does not match the checked action or feature contract")
        for h in range(1,wrist.HORIZON+1):
            model = wrist.net() if legacy else network()
            state = {key:torch.from_numpy(weights[f"horizon_{h}_{key}"]) for key in model.state_dict()}
            model.load_state_dict(state,strict=True)
            result[h] = model.eval()
    return result


def shortest(e, h, edges, actions):
    def rank(a):
        jump = edges[source(h),a]["duration_s"]
        return jump+.3*edges[a,HOME]["duration_s"]
    return min(actions,key=rank)


def possible(e, edges, labels):
    valid = []
    for n in (2,3):
        for h in itertools.permutations(wrist.ACTIONS,n):
            if any(a not in legal_actions(edges,h[:i]) or (i>0 and wrist.admission(e.views,h[:i]))
                   for i,a in enumerate(h)):
                continue
            q = joint.quality(e,h,labels)
            if q is not None and all(r["strong"] for r in q):
                valid.append(h)
    return valid


def replay(policy, items, graphs, labels, opportunity):
    rows = []
    for e in items:
        h, duration, distance, status = (),0.,0.,"seek"
        edges = graphs[e.tree]
        for _ in range(wrist.HORIZON):
            legal = legal_actions(edges,h)
            if not legal:
                break
            a = policy(e,h,edges,legal)
            if a not in legal:
                raise ValueError("Policy attempted an unverified joint-space direction")
            path = edges[source(h),a]
            duration += path["duration_s"]
            distance += path["path_l1_rad"]
            h += (a,)
            status = wrist.result(e,h)
            if status!="seek":
                break
        if h:
            duration += terminal_cost(edges,h)
            distance += edges[h[-1],HOME]["path_l1_rad"]
        reward,_ = evidence_score(e,h,labels)
        rows.append(dict(tree=e.tree,result=status,strong_pair=reward==1.,order=h,
                         return_planned=bool(h),duration_s=duration,joint_path_l1_rad=distance))
    moved = [r for r in rows if r["order"]]
    n = len(moved)
    return dict(rows=rows,outcomes=dict(Counter(r["result"] for r in rows)),strong_pairs=sum(r["strong_pair"] for r in rows),
                moves_admissible=n,reference_oracle=sum(bool(opportunity[e.tree]) for e in items),
                mean_time_moved_s=sum(r["duration_s"] for r in moved)/n if n else None,
                mean_joints_moved_l1_rad=sum(r["joint_path_l1_rad"] for r in moved)/n if n else None)


def checked_graphs(root, data):
    freeze,summary = (read(root/p) for p in ("protocol.json","summary.json"))
    require_hashes(freeze["inputs"])
    if (freeze["schema"]!=GRAPH or summary["schema"]!=GRAPH or
            summary["protocol_sha256"]!=file_hash(root/"protocol.json") or freeze["camera_archive"]!=str(data)):
        raise ValueError("Mechanics must refer to exactly the same calibrated camera archive")
    cohort = read(data/"protocol.json")
    sources = fingerprints([root/"protocol.json",root/"summary.json",*map(lambda r:Path(r["file"]),summary["records"])])
    indexed = {c["tree"]:c for c in cohort["cases"]}
    if len(summary["records"])!=len(indexed) or indexed.keys()!={r["tree"] for r in summary["records"]}:
        raise ValueError("Missing or duplicate mechanically screened trees")
    graphs = {}
    for row in summary["records"]:
        path = row["file"]
        if not Path(path).resolve().is_relative_to(root) or sources[path]!=row["sha256"]:
            raise ValueError("The checked graph changed or escaped its registered directory")
        tree = row["tree"]
        record = read(Path(path))
        if record["tree"]!=tree or indexed[tree]["base"]!=record["base"]:
            raise ValueError("Kinematic queries are no longer aligned with the image capture")
        graphs[tree] = planned_edges(record)
    return graphs,sources


def paired_effect(scores, trees, after, before, metric):
    def tree_scores(tag):
        runs = [tag] if tag in scores else [f"{tag}_{s}" for s in wrist.SEEDS]
        contents = [{r["tree"]:float(r[metric]) for r in scores[run]["rows"]} for run in runs]
        return np.array([sum(r.get(t,0.) for r in contents)/len(contents) for t in trees])
    delta = tree_scores(after)-tree_scores(before)
    simulated = np.random.default_rng(20261121).choice(delta,size=(4000,len(trees)),replace=True).mean(axis=1)
    return dict(delta=float(delta.mean()),ci95=np.quantile(simulated,[.025,.975]).tolist(),paired_trees=len(trees),
                unit="probability" if metric=="strong_pair" else "planned arm seconds per registered tree")


def run(data, labels_file, graph_root, prior, roster, output):
    folds, labels, files = joint.labelled_views(data,labels_file)
    cfg = read(data/"protocol.json")
    if cfg["inputs"].get(str(roster))!=file_hash(roster):
        raise ValueError("The preregistered tree denominator must match the native archive")
    keys, registered = projected.group_index(read(roster),cfg)
    geometry, graph_files = checked_graphs(graph_root,data)
    transformed = projected.project_archive(data,folds)
    pools, projections = projected.groups(folds,keys),projected.groups(transformed,keys)
    opportunity = {e.tree:possible(e,geometry[e.tree],labels) for batch in folds.values() for e in batch}
    old = read(prior)
    if old["sources"].get(str(data/"protocol.json"))!=file_hash(data/"protocol.json"):
        raise ValueError("Historical checkpoints must be fitted on this cohort only")
    output.mkdir(parents=True,exist_ok=False)
    settings, scores = [],defaultdict(dict)
    def score(name, data_fold, policy):
        for k,batch in data_fold.items():
            scores[k][name] = replay(policy,batch,geometry,labels,opportunity)
    score("fixed",pools,lambda e,h,g,actions:actions[0])
    score("shortest",pools,shortest)
    score("projected_heuristic",projections,lambda e,h,g,actions:projected.heuristic(e,h,actions))
    for dataset, score_data, caption, visual in ((folds,pools,"geometry",False),
            (folds,pools,"rgbd",True),(transformed,projections,"projected",True)):
        layers = transition_graph(dataset["train"],geometry,labels)
        for seed in wrist.SEEDS:
            if caption=="projected":
                item, = [r for r in old["settings"] if r["name"]==f"joint_projected_{seed}"]
                path = Path(item["checkpoint"])
                require_hashes({str(path):item["sha256"]})
                files[str(path)] = item["sha256"]
                model = load_models(path,legacy=True)
                score(f"masked_prior_{seed}",score_data,lambda e,h,g,a:wrist.act(model,e,h,a,True))
            fitted, log = fit(layers,geometry,seed,visual)
            name = f"mechanical_{caption}_{seed}"
            path = output/f"{name}.npz"
            tensors = {f"horizon_{r}_{k}":v.detach().numpy() for r,estimator in fitted.items() for k,v in estimator.state_dict().items()}
            np.savez_compressed(path,**tensors,schema=SCHEMA,actions=wrist.HYPOTHESES,use_vision=visual,features=caption)
            settings.append(dict(name=name,checkpoint=str(path),sha256=file_hash(path),seed=seed,loss=log))
            score(name,score_data,lambda e,h,g,a:choose(fitted,e,h,g,a,visual))
            print(json.dumps(dict(fit=name)),flush=True)
    files.update(graph_files|fingerprints([Path(__file__),prior,roster]))
    require_hashes(files)
    effects = {name:{control:{metric:paired_effect(scores[name],sorted(t for t in keys if keys[t]==name),
                  "mechanical_projected",control,metric) for metric in ("strong_pair","duration_s")}
                  for control in ("fixed","shortest","mechanical_rgbd","masked_prior")}
               for name in ("strict","secondary")}
    save(output/"comparison.json",dict(schema=SCHEMA,inputs=files,settings=settings,registered=registered,scores=scores,
        mechanical_oracle={k:sum(bool(opportunity[e.tree]) for e in b) for k,b in pools.items()},
        possible_paths={t:len(v) for t,v in opportunity.items()},paired_effects=effects,
        scope="Reanalysis of the V28 cohort. Only camera evidence and checked planned trajectories. No measured execution or generalization to another orchard."))
    print(json.dumps({k:{n:[v["strong_pairs"],v["reference_oracle"],v["mean_time_moved_s"]] for n,v in s.items()}
                     for k,s in scores.items() if k in ("strict","secondary")}),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data","labels","graphs","prior","roster","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    run(a.data,a.labels,a.graphs,a.prior,a.roster,a.output)


if __name__=="__main__":
    main()
