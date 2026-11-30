"""Fit and freeze approach-relative action heads on real synchronized Gazebo episodes."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from task_vla_wire import Action, task_views
from .catalog import file_hash
from .collect import verified_episode
from .joint_stations import read, save
from .timing_cues import CHOICES, MODES, PROGRESS_LENGTH, SCHEMA, TimingVotes, displacement, distance_rule, features, measure, rerank


SEEDS = (174, 431, 789)


def demonstration(path, site, cover=False):
    with np.load(path, allow_pickle=False) as frame:
        name = str(frame["selected_site" if "selected_site" in frame.files else "selected"].item())
        if name != site:
            raise ValueError("The selected teaching fruit changed")
        actions = [Action(a) for a in frame["actions"]]
        index, = [i for i, a in enumerate(actions) if a == Action.PREGRASP]
        closed, = [i for i, a in enumerate(actions) if a == Action.CLOSE]
        detached, = [i for i, a in enumerate(actions) if a == Action.DETACH]
        if (not index+1 < closed < detached or actions[closed-1] != Action.ADVANCE or
                actions[-1] != Action.FINISH):
            raise ValueError("Require a full demonstrated approach and contact sequence")
        views, state = frame["views"], frame["state"]
        found = [measure(views[i], state[i], cover=cover) for i in range(index+1, detached+1)]
    anchor = found[0]
    arrived = found[closed-index-1]
    travel, _, _ = displacement(arrived, anchor)
    if not .055 <= travel <= .094:
        raise ValueError("Demonstration has no physically recorded forward approach")
    clips = []
    for k, (now, action) in enumerate(zip(found, actions[index+1:detached+1], strict=True)):
        left = float(np.clip(displacement(arrived, now)[0]/PROGRESS_LENGTH, 0., 1.25))
        clips.append(dict(source=str(path), index=k+index+1, label=CHOICES.index(action if action in CHOICES else None),
                          remaining=left, now=now, anchor=anchor, prior=found[max(0, k-1)]))
    return clips


def get_site(path):
    with np.load(path, allow_pickle=False) as x:
        return str(x["selected_site" if "selected_site" in x.files else "selected"].item())


def authored(run, trees):
    harvest = read(run/"harvest.json")
    mission = read(run/"mission.json")
    if mission["manifest"].get("paper_context_site") is not None:
        target = next(e["site"] for e in harvest["events"] if e["event"]=="vla_target_selected")
    else:
        target = mission["manifest"]["paper_target_site"]
    raw = run/"whole_task/raw"
    clipped, used = [], set()
    for event in harvest["events"]:
        phase = event.get("guard_state")
        if event["event"] == "pregrasp_reobservation":
            file = run/event["model_input"]
            phase = "pregrasp"
        elif (event["event"] == "task_policy_step" and phase in ("pregrasp", "at_stem", "contact") and
              "model_input" in event):
            file = run/event["model_input"]
        else:
            continue
        if file in used:
            continue
        used.add(file)
        frame = raw/file.name
        if not frame.is_file():
            raise ValueError(f"Missing synchronized physical archive: {frame}")
        expected = {"pregrasp": Action.ADVANCE, "at_stem": Action.CLOSE, "contact": None}[phase]
        clipped.append(dict(phase=phase, scores=event["scores"], raw=str(frame), frame=str(file),
                            label=CHOICES.index(expected)))
    if not clipped or clipped[0]["phase"] != "pregrasp":
        raise ValueError("This replay needs a freshly observed pregrasp anchor")
    return dict(run=str(run), site=target, tree=trees[target], clips=clipped)


def freeze(args):
    src, catalogue = args.source.resolve(), args.catalogue.resolve()
    plan = read(src)
    trees = {r["site"]: r["tree"] for r in read(catalogue)["sites"]}
    files = [src, catalogue, Path(__file__), Path(__file__).with_name("timing_cues.py")]
    folds = {}
    for split, paths in (("train", [r["path"] for r in plan["old_train"]+plan["train"]]),
                         ("calibration", plan["old_cal"]+[r["path"] for r in plan["calibration"]]),
                         ("test_teacher", args.demonstration)):
        rows = []
        for value in paths:
            p = Path(value).resolve()
            site = get_site(p)
            if split == "test_teacher":
                verified_episode(p.parents[1], site, 0)
                files.extend([p.parents[1]/"mission.json", p.parents[1]/"harvest.json"])
            elif file_hash(p) != plan["inputs"][str(p)]:
                raise ValueError("Prior source demonstration changed")
            rows.append(dict(path=str(p), site=site, tree=trees[site]))
            files.append(p)
        folds[split] = rows
    # Older per-episode splits let some trees appear twice. Keep explicit tree-level
    # calibration groups and never use an episode from a training tree to tune.
    reserve = set(args.calibration_tree)
    if not reserve <= {r["tree"] for r in folds["train"]}:
        raise ValueError("Reserved calibration tree not found among teaching runs")
    moved = [r for r in folds["train"] if r["tree"] in reserve]
    folds["train"] = [r for r in folds["train"] if r["tree"] not in reserve]
    trained = {r["tree"] for r in folds["train"]}
    excluded = [r for r in folds["calibration"] if r["tree"] in trained]
    folds["calibration"] = [r for r in folds["calibration"] if r["tree"] not in trained]+moved
    tests = [authored(p.resolve(), trees) for p in args.live]
    for case in tests:
        files += [Path(case["run"])/f for f in ("harvest.json", "mission.json")]
        files += [Path(s[key]) for s in case["clips"] for key in ("frame", "raw")]
    recorded = [{r["tree"] for r in folds[part]} for part in ("train", "calibration", "test_teacher")]
    if recorded[0]&recorded[1] or (recorded[0]|recorded[1])&(recorded[2]|{r["tree"] for r in tests}):
        raise ValueError("Require tree-disjoint labels, calibration and evaluation")
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output/"protocol.json", dict(schema=SCHEMA, **folds, tests=tests, seeds=SEEDS,
         reserved_calibration_trees=sorted(reserve), excluded_overlapping_calibration=excluded,
         inputs={str(p.resolve()): file_hash(p) for p in files},
         scope="Use observed tool-frame displacement before closing and an auxiliary remaining-approach target. No closed-loop claim."))
    print(json.dumps(dict(episodes={key:len(v) for key,v in folds.items()}, test_trees=sorted({r["tree"] for r in tests}))), flush=True)


def live_features(case):
    out, frames = [], []
    for data in case["clips"]:
        with np.load(data["raw"], allow_pickle=False) as x:
            tcp = x["tcp_in_base"]
            xyz = np.asarray(tcp[:3])*2.
            vec = Rotation.from_quat(tcp[3:]).apply([0, 0, 1])
            state = np.r_[x["joint_positions"][-2:]/.0089, xyz, vec, np.zeros(12)]
            wrist = task_views(x["wrist_rgb"], x["wrist_depth_m"], x["overview_rgb"])
            frames.append(measure(wrist, state))
        out.append(data | dict(source=data["raw"], now=frames[-1], prior=frames[-2] if len(frames)>1 else frames[0], anchor=frames[0]))
    return out


def matrix(rows, mode):
    return np.stack([features(r["now"], r["prior"], r["anchor"], mode) for r in rows])


def train_model(rows, mode, seed):
    torch.manual_seed(seed)
    x = matrix(rows, mode)
    median, sd = x.mean(axis=0), np.maximum(x.std(axis=0), .018)
    xi = torch.from_numpy((x-median)/sd)
    y = torch.tensor([r["label"] for r in rows])
    left = torch.tensor([r["remaining"] for r in rows], dtype=torch.float32)
    count = torch.bincount(y, minlength=3)
    w = len(y)/(3.*count.float())
    dim = x.shape[1]
    model = nn.Sequential(nn.Linear(dim, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 4))
    optim = torch.optim.AdamW(model.parameters(), lr=.006, weight_decay=.1)
    generator = torch.Generator().manual_seed(seed+11)
    for _ in range(250):
        optim.zero_grad(set_to_none=True)
        noisy = xi+torch.randn(xi.shape, generator=generator)*.035
        out = model(noisy)
        loss = F.cross_entropy(out[:, :3], y, weight=w)
        if mode == "progress_supervised":
            loss += .60*F.smooth_l1_loss(out[:, 3].sigmoid()*1.25, left)
        loss.backward()
        optim.step()
    return dict(mean=median, sd=sd, **{k: v.detach().numpy() for k, v in model.state_dict().items()})


def classify(model, threshold, r, mode):
    p, rem = TimingVotes.infer(model, features(r["now"], r["prior"], r["anchor"], mode))
    choice = int(p.argmax())
    action = CHOICES[choice] if p[choice]>=threshold else None
    if mode == "progress_supervised" and (action==Action.ADVANCE and rem<.42 or action==Action.CLOSE and rem>.25):
        action = None
    return action, p.tolist(), rem, choice


def tally(rows, choose):
    details = []
    for r in rows:
        action, scores, remaining, sample = choose(r)
        details.append(dict(source=r["source"], label=r["label"], prediction=sample,
            authorized=None if action is None else action.name, right=action is not None and action == CHOICES[r["label"]],
            wrong=action is not None and action != CHOICES[r["label"]], estimation=remaining, probabilities=scores))
    return dict(n=len(rows), correct=sum(r["right"] for r in details), incorrect=sum(r["wrong"] for r in details), entries=details)


def fit(args):
    root = args.output.resolve()
    protocol = root/"protocol.json"
    plan = read(protocol)
    if plan["schema"] != SCHEMA or any(file_hash(Path(x)) != sha for x,sha in plan["inputs"].items()):
        raise ValueError("The frozen training, calibration, or evaluation source has changed")
    torch.set_num_threads(2)
    groups = {p: [r for c in plan[p] for r in demonstration(Path(c["path"]), c["site"])]
              for p in ("train", "calibration", "test_teacher")}
    groups["test_teacher_covered"] = [r for c in plan["test_teacher"] for r in demonstration(Path(c["path"]), c["site"], True)]
    live = [(c, live_features(c)) for c in plan["tests"]]
    train, cal = groups["train"], groups["calibration"]
    if not all({r["label"] for r in rows}=={0,1,2} for rows in (train,cal)):
        raise ValueError("Both supervision and calibration must contain both transitions and abstentions")
    models = {}
    for mode in MODES:
        models[mode] = []
        for seed in SEEDS:
            params = train_model(train, mode, seed)
            wrong = [max(prob) for r in cal for _,prob,_,pred in [classify(params, .0, r, mode)]
                     if pred != r["label"] and pred < 2]
            threshold = max(.85, float(np.nextafter(max(wrong, default=0.), np.inf)))
            p = root/f"{mode}_{seed}.npz"
            with p.open("xb") as stream:
                np.savez_compressed(stream, **params)
            score = {key:tally(rows, lambda r: classify(params, threshold, r, mode)) for key,rows in groups.items() if key!="train"}
            models[mode].append(dict(seed=seed, path=str(p), sha256=file_hash(p), threshold=threshold, evidence=score))
    path = root/"head.json"
    save(path, dict(schema=SCHEMA, protocol_sha256=file_hash(protocol), models=models))
    frozen = TimingVotes(path)
    evaluations = []
    for case, rows in live:
        trace = []
        for r in rows:
            vote, records = frozen(r["now"], r["prior"], r["anchor"])
            rule = distance_rule(r["now"], r["anchor"])
            result = rerank(r["phase"], r["scores"], vote, rule)
            trace.append(dict(frame=r["frame"], phase=r["phase"], class_label=r["label"], ensemble=records,
                             vote=None if vote is None else vote.name, independent_distance_rule=None if rule is None else rule.name,
                             adjusted=None if result is None else dict(result, action=result["action"].name,
                               original_action=result["original_action"].name)))
        evaluations.append(dict(run=case["run"], tree=case["tree"], steps=trace))
    save(root/"replay.json", dict(head_sha256=file_hash(path), archived=evaluations,
        rule={k:tally(rows, lambda r: (distance_rule(r["now"],r["anchor"]),None,None,-1))
              for k,rows in groups.items() if k!="train"},
        counts={k:Counter(r["label"] for r in v) for k,v in groups.items()}))
    print(json.dumps({mode:[(r["evidence"]["test_teacher"]["correct"], r["evidence"]["test_teacher"]["incorrect"])
                            for r in batch] for mode,batch in models.items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for label, fn in (("freeze", freeze), ("fit", fit)):
        entry = commands.add_parser(label)
        entry.add_argument("--output", type=Path, required=True)
        entry.set_defaults(fn=fn)
        if label == "freeze":
            entry.add_argument("--source", type=Path, required=True)
            entry.add_argument("--catalogue", type=Path, required=True)
            entry.add_argument("--calibration-tree", type=int, action="append", default=[])
            entry.add_argument("--demonstration", type=Path, required=True, action="append")
            entry.add_argument("--live", type=Path, required=True, action="append")
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
