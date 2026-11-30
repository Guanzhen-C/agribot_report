"""Finite-budget fitted Q learning from fully logged harvest-planning responses."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .catalog import file_hash
from .chain_learning import STAGES, Scorer
from .chain_train import SweepModel
from .repeat_study import load_groups, read, save_new, tree_interval


HORIZON, DISCOUNT, CHECK_COST = 3, .98, .025
METHODS = ("q_without_feedback", "q_with_stage_feedback")


def failure_stages(labels):
    invalid = labels == 0
    return np.where(invalid.any(axis=-1), invalid.argmax(axis=-1), -1)


def levels_for(failures):
    """Enumerate histories using only already attempted failures in each logged round."""
    groups, rounds, directions = failures.shape
    levels, previous = {}, {}
    for rem in range(1, HORIZON+1):
        mapping, refs, history, transitions, rewards = {}, [], [], [], []
        for g in range(groups):
            for r in range(rounds):
                failure = failures[g, r]
                rejected = np.flatnonzero(failure >= 0).tolist()
                for n in range(HORIZON-rem+1):
                    for tried in combinations(rejected, n):
                        mask = sum(1 << i for i in tried)
                        mapping[g, r, mask] = len(refs)
                        entry = np.full(directions, -1, dtype=np.int64)
                        entry[list(tried)] = failure[list(tried)]
                        refs.append(g)
                        history.append(entry)
                        rewards.append((failure == -1).astype(np.float32)-CHECK_COST)
                        link = np.full(directions, -1, dtype=np.int64)
                        if rem > 1:
                            for a in rejected:
                                if entry[a] < 0:
                                    link[a] = previous[g, r, mask | (1 << a)]
                        transitions.append(link)
        levels[rem] = tuple(torch.from_numpy(np.asarray(part)) for part in (refs, history, transitions, rewards))
        previous = mapping
    return levels


def q_targets(reward, successor, continuation):
    target = reward.clone()
    if continuation is not None:
        available = successor >= 0
        target[available] += DISCOUNT*continuation[successor[available]]
    return target


class ValueNet(nn.Module):
    def __init__(self, feedback):
        super().__init__()
        self.encoder = SweepModel()
        self.context = nn.Linear(32+2*len(STAGES), 16)
        self.value = nn.Sequential(nn.Linear(2*(32+len(STAGES))+16, 32), nn.ReLU(), nn.Linear(32, 1))
        self.feedback = feedback

    def embed(self, x):
        flat = x.flatten(0, 1)
        inputs = torch.cat((self.encoder.common_features(flat), self.encoder(flat)), dim=-1)
        return inputs.reshape(*x.shape[:2], -1)

    def forward(self, x, refs, past):
        features = self.embed(x)[refs]
        if self.feedback:
            tried = (past >= 0).unsqueeze(-1)
            stages = F.one_hot(past.clamp_min(0), num_classes=len(STAGES)).float()
            history = F.relu(self.context(torch.cat((features, stages), dim=-1)))
            context = (history*tried).sum(dim=1)/tried.sum(dim=1).clamp_min(1)
        else:
            context = features.new_zeros((len(features), 16))
        scene = features.mean(dim=1, keepdim=True).expand_as(features)
        repeated = context[:, None, :].expand(-1, features.shape[1], -1)
        return self.value(torch.cat((features, scene, repeated), dim=-1)).squeeze(-1)


def fit_models(x, failures, mode, seed, epochs):
    levels = levels_for(failures)
    feedback = mode == "q_with_stage_feedback"
    models, batches = {}, {}
    continuation = None
    for rem in range(1, HORIZON+1):
        refs, past, successor, reward = levels[rem]
        valid = past == -1
        target = q_targets(reward, successor, continuation)
        weights = 1.+4.*(target > .05)
        torch.manual_seed(seed)
        network = ValueNet(feedback)
        optimizer = torch.optim.AdamW(network.parameters(), lr=.0015, weight_decay=.01)
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            pred = network(x, refs, past)
            loss = (F.smooth_l1_loss(pred, target, reduction="none", beta=.20)*weights)[valid].mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Fitted Q regression produced non-finite loss")
            loss.backward()
            optimizer.step()
        network.eval()
        with torch.no_grad():
            continuation = network(x, refs, past).masked_fill(~valid, -torch.inf).amax(dim=-1).clamp(-.1, 1.)
        models[rem] = network
        batches[str(rem)] = dict(histories=len(refs), permitted_transitions=int(valid.sum()), loss=float(loss.detach()))
    return models, batches


def ranking(models):
    @torch.no_grad()
    def score(x, past, rem):
        features = torch.from_numpy(x[None])
        return models[rem](features, torch.zeros(1, dtype=torch.long), torch.from_numpy(past[None]))[0].numpy()
    return score


def rollout(x, labels, cost, policy):
    past = np.full(len(labels), -1, dtype=np.int64)
    history = []
    if x is not None:
        for rem in range(HORIZON, 0, -1):
            choices = np.flatnonzero(past == -1)
            scores = policy(x, past.copy(), rem)
            if scores.shape != (len(labels),) or not np.isfinite(scores).all():
                raise ValueError("The decision policy returned invalid scores")
            candidate = int(choices[np.argmax(scores[choices])])
            stage = int(failure_stages(labels[candidate]))
            history.append(dict(index=candidate, first_failed_stage=stage, wall_sec=float(cost[candidate])))
            if stage < 0:
                break
            past[candidate] = stage
    return dict(success=bool(history and history[-1]["first_failed_stage"] < 0), attempts=history)


def evaluate(groups, predictors, seed):
    traces, outcomes, summaries = {}, {}, {}
    for name, predict in predictors.items():
        sequences = [[rollout(g["x"], y, cost, predict) for y, cost in zip(g["y"], g["cost"], strict=True)] for g in groups]
        outcomes[name] = [np.array([r["success"] for r in group]) for group in sequences]
        flat = [r for runs in sequences for r in runs]
        calls = [step for r in flat for step in r["attempts"]]
        summaries[name] = dict(verified=sum(r["success"] for r in flat), calls=len(calls),
                               wall_sec=sum(step["wall_sec"] for step in calls))
        traces[name] = {g["id"]: runs for g, runs in zip(groups, sequences, strict=True)}
    for name, stat in summaries.items():
        stat["vs_q_without_feedback"] = tree_interval(groups, outcomes[name], outcomes["q_without_feedback"], seed)
    return dict(stations=len(groups), trees=len({g["tree"] for g in groups}),
                station_rounds=sum(len(g["y"]) for g in groups), methods=summaries, traces=traces)


def static_reference(path, angles):
    scorer = Scorer(path)
    if scorer.angles != angles:
        raise ValueError("The reference must use the same direction choices")
    return {"static_repeat_flat": lambda x, past, rem: scorer.score(x),
            "fixed": lambda x, past, rem: -np.arange(len(angles), dtype=float)}


def run(args):
    urdf = args.urdf.resolve()
    groups, train_protocol, sources = load_groups(args.train.resolve(), urdf, ("train", "validation"))
    train = [g for g in groups if g["split"] == "train" and g["x"] is not None]
    if not train:
        raise ValueError("No visible training poses")
    train_trees = {g["tree"] for g in groups}
    features = torch.from_numpy(np.stack([g["x"] for g in train]))
    outcomes = failure_stages(np.stack([g["y"] for g in train]))
    if not (outcomes == -1).any() or not (outcomes >= 0).any():
        raise ValueError("Training requires successful and failed direction checks")
    args.output.mkdir(parents=True, exist_ok=False)
    control = args.reference.resolve()
    angles = train_protocol["angles"]
    methods, weights = {}, {}
    predict = static_reference(control, angles)
    for mode in METHODS:
        models, counts = fit_models(features, outcomes, mode, args.seed, args.epochs)
        archive = args.output / f"{mode}.pt"
        torch.save({r: model.state_dict() for r, model in models.items()}, archive)
        predict[mode] = ranking(models)
        weights[mode] = dict(file=archive.name, sha256=file_hash(archive))
        methods[mode] = counts
        print(json.dumps(dict(mode=mode, by_remaining=counts)), flush=True)
    validation = evaluate([g for g in groups if g["split"] == "validation"], predict, args.seed)
    settings = dict(angles=angles, horizon=HORIZON, discount=DISCOUNT, check_cost=CHECK_COST, seed=args.seed, epochs=args.epochs,
                    train_fingerprint=sources, weights=weights, methods=methods, validation=validation,
                    train_trees=sorted(train_trees), train_stations=len(train),
                    reference=dict(path=str(control), sha256=file_hash(control)))
    save_new(args.output / "fit.json", settings)
    summary = {"validation": {k: v for k, v in validation.items() if k != "traces"}}
    if args.test is not None:
        test, protocol, evidence = load_groups(args.test.resolve(), urdf, ("test_unseen_tree",))
        if train_trees & {g["tree"] for g in test} or any(
                train_protocol[k] != protocol[k] for k in ("angles", "ik_sec", "plan_sec", "rounds")):
            raise ValueError("Test overlaps development trees or uses different solver budgets")
        result = evaluate(test, predict, args.seed)
        result.update(fit_sha256=file_hash(args.output / "fit.json"), evidence_sha256=evidence,
                      endpoint="Counterfactual query order on fixed MoveIt traces only; no arm command")
        save_new(args.output / "test.json", result)
        summary["test"] = {k: v for k, v in result.items() if k not in ("traces", "evidence_sha256")}
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "test", "urdf", "output", "reference"):
        parser.add_argument("--"+name, type=Path, required=name != "test")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--seed", type=int, default=224)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 200 or args.seed < 0:
        parser.error("Invalid offline learning budget")
    torch.set_num_threads(2)
    run(args)


if __name__ == "__main__":
    main()
