"""Offline fitted Q iteration for choosing the next embodied camera observation."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .active_views import (DISCOUNT, FEATURE_DIM, HORIZON, OFFSETS, SCHEMA, certify, legal_successors, move_cost,
                           transition_features, wrong_or_right)
from .catalog import file_hash
from .joint_stations import read, save


METHODS = ("geometry_q", "shuffled_q", "matched_view_q")
SIZES = (FEATURE_DIM+5, 64, 32, 1)
MODEL_SCHEMA = "paired-actuator-view-fqi-v1"
VALID = (True,)*len(OFFSETS)


@dataclass(frozen=True)
class Step:
    view: int
    result: str
    anchor: list | None
    features: np.ndarray | None


def recognize(episode, index, previous):
    frame = episode["frames"][index]
    if frame is None:
        return Step(index, "unavailable", previous, None)
    pair, anchor = certify(frame["candidates"], frame["base"], previous)
    result = wrong_or_right(pair, episode["expected_centers"], frame["base"])
    return Step(index, {-1: "wrong", 0: "seek", 1: "correct"}[result], anchor, frame["features"])


def trees_and_frames(directory, specfile):
    spec = read(specfile)
    capture = read(directory / "summary.json")
    if (spec["schema"] != SCHEMA or list(OFFSETS) != spec["offsets"] or capture["protocol_sha256"] != file_hash(specfile) or
            capture["detector"]["fit_sha256"] != spec["detector_fit_sha256"]):
        raise ValueError("The dataset is not the registered mounted-view capture")
    raws = {(r["tree"], r["replica"], r["index"]): r for r in capture["records"]}
    if len(raws) != len(capture["records"]):
        raise ValueError("Duplicate active observation capture")
    episodes, seen = defaultdict(list), set()
    for case in spec["cases"]:
        if case["tree"] in seen:
            raise ValueError("The same tree appears twice in the protocol")
        seen.add(case["tree"])
        for replica in range(len(case["bases"])):
            entries = []
            for index in range(len(OFFSETS)):
                item = raws.pop((case["tree"], replica, index))
                if "path" not in item:
                    entries.append(None)
                    continue
                name = (directory / item["path"]).resolve()
                if not name.is_relative_to(directory) or file_hash(name) != item["sha256"]:
                    raise ValueError(f"Recorded RGB-D changed: {name}")
                with np.load(name, allow_pickle=False) as frame:
                    if not np.array_equal(frame["measured_base"], item["base"]):
                        raise ValueError("The live projection and episode base disagree")
                    features = frame["features"]
                entries.append(dict(base=item["base"], candidates=item["candidates"], features=features))
            episodes[case["fold"]].append(dict(tree=case["tree"], replica=replica, stratum=case["stratum"],
                                              expected_centers=case["expected_centers"], frames=entries))
    if raws or set(episodes) != {"train", "validation", "holdout"}:
        raise ValueError("The registered splits and rendered captures are not a bijection")
    return episodes


def replay(episode, policy):
    state = recognize(episode, 0, None)
    steps, value = [], 0.
    for remaining in range(HORIZON, 0, -1):
        legal = legal_successors(state.view, VALID)
        if state.result != "seek" or not legal:
            break
        next_index = policy(state, remaining, legal)
        if next_index is None:
            break
        if next_index not in legal:
            raise ValueError("View policy selected an unregistered segment")
        following = recognize(episode, next_index, state.anchor)
        discount = DISCOUNT**len(steps)
        value += discount*(-move_cost(state.view, next_index)+reward_for(following.result))
        steps.append(dict(source=state.view, destination=following.view, result=following.result, retained=state.anchor is not None))
        state = following
    return dict(tree=episode["tree"], replica=episode["replica"], stratum=episode["stratum"], outcome=state.result, steps=steps,
                travel_m=OFFSETS[state.view], return_=value if steps else reward_for(state.result))


def reward_for(label):
    return {"correct": 1., "wrong": -1., "seek": 0., "unavailable": -.20}[label]


def sampled_levels(episodes):
    levels = defaultdict(list)

    def census(episode, state, remaining):
        if state.result != "seek" or not remaining:
            return
        for index in legal_successors(state.view, VALID):
            child = recognize(episode, index, state.anchor)
            levels[remaining].append((state, child, episode["tree"]))
            census(episode, child, remaining-1)

    for episode in episodes:
        census(episode, recognize(episode, 0, None), HORIZON)
    return levels


def vector(state, target, remaining, vision):
    return transition_features(state.features, state.view, target, remaining, state.anchor is not None and vision, include_camera=vision)


def network():
    return nn.Sequential(nn.Linear(SIZES[0], SIZES[1]), nn.ReLU(), nn.Linear(SIZES[1], SIZES[2]), nn.ReLU(),
                         nn.Linear(SIZES[2], SIZES[3]))


def fit_policy(levels, method, seed, epochs):
    vision = method != "geometry_q"
    models, stats = {}, {}
    rng = np.random.default_rng(seed)
    for remaining in range(1, HORIZON+1):
        transitions = levels[remaining]
        if len(transitions) < 10:
            raise ValueError("Insufficient registered observation transitions to fit the horizon")
        x = np.stack([vector(now, child.view, remaining, vision) for now, child, _ in transitions])
        target = np.array([reward_for(child.result)-move_cost(now.view, child.view) for now, child, _ in transitions], dtype=np.float32)
        if remaining > 1:
            with torch.no_grad():
                for i, (_, child, _) in enumerate(transitions):
                    available = legal_successors(child.view, VALID)
                    if child.result == "seek" and available:
                        choices = torch.from_numpy(np.stack([vector(child, a, remaining-1, vision) for a in available]))
                        target[i] += DISCOUNT*float(models[remaining-1](choices).max().clamp(-1., 1.))
        aligned = target.copy()
        if method == "shuffled_q":
            groups = defaultdict(list)
            for i, (before, after, _) in enumerate(transitions):
                groups[before.view, after.view].append(i)
            for same_action in groups.values():
                target[same_action] = aligned[rng.permutation(same_action)]
        x, y = torch.from_numpy(x), torch.from_numpy(target)
        torch.manual_seed(seed+remaining)
        model = network()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.01)
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            loss = F.smooth_l1_loss(model(x).squeeze(1), y, beta=.20)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite fitted Q loss")
            loss.backward()
            optimizer.step()
        model.eval()
        models[remaining] = model
        stats[str(remaining)] = dict(transitions=len(transitions), trees=len({t for _, _, t in transitions}),
                                     outcomes=dict(Counter(child.result for _, child, _ in transitions)),
                                     original_target_mean=float(aligned.mean()), training_target_mean=float(target.mean()),
                                     shuffled_labels=int(np.count_nonzero(target != aligned)), loss=float(loss.detach()))
    return models, stats


class ViewValue:
    """Runtime weights contain only the fitted action values, not replay outcomes."""

    def __init__(self, path, expected_sha256=None):
        if expected_sha256 is not None and file_hash(path) != expected_sha256:
            raise ValueError("The registered observation checkpoint changed")
        with np.load(path, allow_pickle=False) as data:
            if data["schema"].item() != MODEL_SCHEMA or data["offsets"].tolist() != list(OFFSETS):
                raise ValueError("Incompatible observation checkpoint")
            self.vision = bool(data["include_camera"].item())
            self.model = {remaining: [(data[f"{remaining}_{i}_weight"], data[f"{remaining}_{i}_bias"]) for i in range(3)]
                          for remaining in range(1, HORIZON+1)}
        if any(matrix.shape != (SIZES[i+1], SIZES[i]) or bias.shape != (SIZES[i+1],) or
               not np.isfinite(matrix).all() or not np.isfinite(bias).all()
               for layers in self.model.values() for i, (matrix, bias) in enumerate(layers)):
            raise ValueError("Observation checkpoint contains invalid weight arrays")

    def scores(self, state, remaining, legal):
        value = np.stack([vector(state, a, remaining, self.vision) for a in legal])
        for i, (matrix, bias) in enumerate(self.model[remaining]):
            value = value@matrix.T+bias
            if i < 2:
                value = np.maximum(value, 0.)
        return value[:, 0]

    def __call__(self, state, remaining, legal):
        return legal[int(self.scores(state, remaining, legal).argmax())]


def checkpoint(path, models, include_camera):
    arrays = {f"{remaining}_{i}_{key}": value.detach().numpy()
              for remaining, model in models.items() for i, layer in enumerate(module for module in model if isinstance(module, nn.Linear))
              for key, value in layer.state_dict().items()}
    np.savez_compressed(path, schema=MODEL_SCHEMA, offsets=OFFSETS, include_camera=include_camera, **arrays)


def summary(rows):
    return dict(cases=len(rows), trees=len({row["tree"] for row in rows}), outcomes=dict(Counter(r["outcome"] for r in rows)),
                moves=sum(len(r["steps"]) for r in rows), travel_m=sum(r["travel_m"] for r in rows),
                mean_return=float(np.mean([r["return_"] for r in rows])) if rows else None)


def compare(first, second, seed):
    differences = defaultdict(list)
    for a, b in zip(first, second, strict=True):
        if (a["tree"], a["replica"]) != (b["tree"], b["replica"]):
            raise ValueError("Unpaired camera evaluation")
        differences[a["tree"]].append(int(a["outcome"] == "correct")-int(b["outcome"] == "correct"))
    by_tree = np.array([np.mean(values) for values in differences.values()])
    sampled = np.random.default_rng(seed).choice(by_tree, (4000, len(by_tree)), replace=True).mean(axis=1)
    return dict(trees=len(by_tree), difference=float(by_tree.mean()), ci95=np.quantile(sampled, [.025, .975]).tolist())


def train(args):
    torch.set_num_threads(2)
    episodes = trees_and_frames(args.capture.resolve(), args.protocol.resolve())
    levels = sampled_levels(episodes["train"])
    args.output.mkdir(parents=True, exist_ok=False)
    saved, checkpoints = {}, {}
    for method in METHODS:
        entries = []
        for seed in args.seeds:
            models, train_stats = fit_policy(levels, method, seed, args.epochs)
            path = args.output / f"{method}_{seed}.npz"
            checkpoint(path, models, method != "geometry_q")
            policy = ViewValue(path)
            calibration = summary([replay(ep, policy) for ep in episodes["validation"]])
            entries.append(dict(seed=seed, path=path.name, sha256=file_hash(path), fit=train_stats, validation=calibration))
        selected = max(entries, key=lambda e: (e["validation"]["mean_return"], -e["seed"]))
        saved[method] = dict(selected=selected, seeds=entries)
        checkpoints[method] = ViewValue(args.output / selected["path"], selected["sha256"])
    protocol = read(args.protocol)
    save(args.output / "fit.json", dict(schema=MODEL_SCHEMA, source=str(args.protocol.resolve()), protocol_sha256=file_hash(args.protocol),
         capture=str(args.capture.resolve()), capture_sha256=file_hash(args.capture / "summary.json"),
         detector_fit_sha256=protocol["detector_fit_sha256"], train_epochs=args.epochs, offsets=OFFSETS, horizon=HORIZON,
         variants=saved, folds={name: sorted({ep["tree"] for ep in rows}) for name, rows in episodes.items()}))
    controls = dict(no_move=lambda s, r, legal: None, fixed_near=lambda s, r, legal: min(legal),
                    fixed_reference=lambda s, r, legal: min(legal, key=lambda i: abs(OFFSETS[i]-.36)),
                    fixed_far=lambda s, r, legal: max(legal))
    outcomes = {name: [replay(ep, policy) for ep in episodes["holdout"]] for name, policy in (controls | checkpoints).items()}
    scores = {name: summary(rows) | dict(by_stratum={stratum: summary([r for r in rows if r["stratum"] == stratum])
              for stratum in {r["stratum"] for r in rows}}) for name, rows in outcomes.items()}
    interval = {name: compare(outcomes["matched_view_q"], outcomes[name], 11681) for name in ("fixed_reference", "shuffled_q", "geometry_q")}
    save(args.output / "holdout.json", dict(metrics=scores, matched_q_difference=interval, episodes=outcomes,
         scope="Evaluation on unchanged held-out rendered trajectories. Does not establish driving or grasp success."))
    print(json.dumps(dict(metrics=scores, matched_q_difference=interval)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("protocol", "capture", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=170)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1119, 1120, 1121])
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Invalid learning budget")
    train(args)


if __name__ == "__main__":
    main()
