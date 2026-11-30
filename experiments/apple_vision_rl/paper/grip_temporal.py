"""Matched temporal-cue study for occluded grasp boundaries; never actuates a robot."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from task_vla_policy import read_episode
from task_vla_wire import Action, RESEARCH_SCHEMA
from .catalog import file_hash
from .grip_phase_fit import live_frames
from .joint_stations import read, save


SCHEMA = "orchard-grasp-temporal-cues-v1"
LABEL = {"pregrasp": 0, "at_stem": 1, "contact": 2}
TRAIN_ACTION = {Action.LEFT: 0, Action.RIGHT: 0, Action.ADVANCE: 0, Action.CLOSE: 1, Action.DETACH: 2}
MODES = ("instant", "mismatched", "temporal")
SEEDS = (113, 511, 853)


def cues(views, state, variant="native"):
    """No inference label, time index, oracle pose, or contact status reaches this head."""
    rgb, depth = views[0], views[1, 0]
    if variant == "occluded":
        # Controlled input intervention, separate from the real mounted images.
        rgb, depth = rgb.copy(), depth.copy()
        rgb[:, 56:224, 64:192] = 0
        depth[56:224, 64:192] = 0
    rgb = rgb[:, 32:224, 32:224].astype(np.float32)/255.
    dep = depth[32:224, 32:224].astype(np.float32)/255.
    chunks = dep.reshape(3, 64, 3, 64).transpose(0, 2, 1, 3)
    use = chunks > 0.
    depth_summary = np.r_[use.mean(axis=(2, 3)).flatten(),
                          (chunks.sum(axis=(2, 3))/np.maximum(use.sum(axis=(2, 3)), 1)).flatten()]
    art = np.r_[state[:8], state[8:20], rgb.mean(axis=(1, 2)), rgb.std(axis=(1, 2)), depth_summary]
    if not np.isfinite(art).all():
        raise ValueError("Temporal cue input is not finite")
    return art.astype(np.float32)


def physical_rows(groups, variant):
    rows = []
    for job in groups:
        if "path" in job:
            images, state, labels, _ = read_episode(Path(job["path"]), RESEARCH_SCHEMA, True)
            observations = [(i, a, cues(rgb, s, variant)) for i, (a, rgb, s) in enumerate(zip(labels, images, state, strict=True))]
            name, labels = job["path"], TRAIN_ACTION
        else:
            observations, name, labels = [], job["run"], LABEL
            for step in job["steps"]:
                with np.load(step["input"], allow_pickle=False) as data:
                    observations.append((step["step"], step["phase"], cues(data["views"], data["state"], variant)))
        for prior, measured in zip(observations, observations[1:]):
            index, event, current = measured
            if event not in labels:
                continue
            if prior[0]+1 != index:
                raise ValueError("History is not the preceding observed decision")
            rows.append(dict(tree=job["tree"], source=name, step=index, wanted=labels[event], current=current, prior=prior[2]))
    return rows


def matrix(rows, mode, seed):
    state, prior = [np.stack([r[key] for r in rows]) for key in ("current", "prior")]
    y = np.asarray([r["wanted"] for r in rows])
    if mode == "mismatched":
        # Retain each genuine prior once, but break its association with the current observation.
        if len(rows) < 2:
            raise ValueError("A mismatched history control needs at least two examples")
        order = np.random.default_rng(seed).permutation(len(rows))
        partners = np.empty_like(order)
        partners[order] = np.roll(order, 1)
        prior = prior[partners]
    history = np.zeros_like(state) if mode == "instant" else state-prior
    return np.c_[state, history].astype(np.float32), y


def freeze(args):
    fit_path = args.data / "plan.json"
    plan = read(fit_path)
    cat = read(args.catalogue)
    trees = {r["site"]: r["tree"] for r in cat["sites"]}
    train = plan["old_train"]+plan["train"]
    learned_trees = {r["tree"] for r in train}
    inputs = [fit_path, args.catalogue, Path(__file__), *(Path(r["path"]) for r in train)]
    for path in [Path(r["path"]) for r in train]:
        if file_hash(path) != plan["inputs"][str(path.resolve())]:
            raise ValueError("A demonstration changed since the earlier data fit")
    development, reserved = plan["live"], []
    for root in args.probe:
        row, paths = live_frames(root.resolve(), trees)
        inputs += paths
        if row["tree"] in learned_trees or any(item["run"] == row["run"] for item in reserved+development):
            raise ValueError("Prospective sensory replay overlaps a labelled tree or archived episode")
        reserved.append(row)
    for row in development:
        for step in row["steps"]:
            path = Path(step["input"])
            if file_hash(path) != plan["inputs"][str(path.resolve())]:
                raise ValueError("Archived sensory record changed")
            inputs.append(path)
    if not reserved or learned_trees.intersection({r["tree"] for r in development}):
        raise ValueError("Require tree-disjoint development and prospectively acquired captures")
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "plan.json", dict(schema=SCHEMA, train=train, archived=development, independent=reserved, seeds=SEEDS,
          inputs={str(p.resolve()): file_hash(p) for p in inputs}, epochs=250,
          scope="Arm phase classification on recorded sequences; no contact-loss negatives or online motion validation."))
    print(json.dumps(dict(train_episodes=len(train), training_trees=len(learned_trees), archive_episodes=len(development),
                          reserved_episodes=len(reserved))), flush=True)


def fit_net(rows, mode, seed, epochs):
    torch.manual_seed(seed)
    x, y = matrix(rows, mode, seed+1)
    center, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .035)
    xi, yi = torch.from_numpy((x-center)/scale), torch.from_numpy(y)
    counts = torch.bincount(yi, minlength=3)
    class_weight = len(yi)/(3.*counts.float())
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 32), torch.nn.SiLU(), torch.nn.Linear(32, 3))
    train = torch.optim.AdamW(net.parameters(), lr=.008, weight_decay=.03)
    for _ in range(epochs):
        train.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(net(xi), yi, weight=class_weight)
        loss.backward()
        train.step()
    return net.eval(), center, scale


def predictions(net, mean, sd, rows, mode, seed):
    x, y = matrix(rows, mode, seed+1)
    with torch.no_grad():
        probabilities = net(torch.from_numpy((x-mean)/sd)).softmax(-1).numpy()
    choice, confidence = probabilities.argmax(axis=1), probabilities.max(axis=1)
    summary = dict(correct=int(np.count_nonzero(choice == y)), total=len(y),
                    accepted85=int(np.count_nonzero(confidence >= .85)),
                    wrong_accepted85=int(np.count_nonzero((confidence >= .85) & (choice != y))))
    report = [dict(tree=row["tree"], source=row["source"], step=row["step"], expected=int(want), predicted=int(found),
                   probabilities=probs.tolist()) for row, want, found, probs in zip(rows, y, choice, probabilities, strict=True)]
    return summary, report


def fit(args):
    protocol = args.output / "plan.json"
    plan = read(protocol)
    if plan["schema"] != SCHEMA or any(file_hash(Path(p)) != sha for p, sha in plan["inputs"].items()):
        raise ValueError("Changed temporal cue protocol")
    train = physical_rows(plan["train"], "native")
    if {p["wanted"] for p in train} != {0, 1, 2}:
        raise ValueError("Need supervision for every boundary")
    cohorts = {(s, m): physical_rows(plan[s], m) for s in ("archived", "independent") for m in ("native", "occluded")}
    torch.set_num_threads(2)
    output = dict(plan_sha256=file_hash(protocol), training_class_counts=Counter(r["wanted"] for r in train), conditions={})
    for mode in MODES:
        result = []
        for seed in plan["seeds"]:
            model, center, scale = fit_net(train, mode, seed, plan["epochs"])
            per_case = {}
            for (split, stress), rows in cohorts.items():
                totals, record = predictions(model, center, scale, rows, mode, seed)
                per_case[split+"_"+stress] = dict(**totals, records=record)
            result.append(dict(seed=seed, metrics=per_case))
            np.savez_compressed(args.output / f"{mode}_{seed}.npz", mean=center, scale=scale,
                                **{key: value.detach().numpy() for key, value in model.state_dict().items()})
        output["conditions"][mode] = result
    save(args.output / "evaluation.json", output)
    print(json.dumps({k: [{s: [m["correct"], m["total"]] for s, m in r["metrics"].items()} for r in v]
                      for k, v in output["conditions"].items()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, fn in (("freeze", freeze), ("fit", fit)):
        sub = commands.add_parser(name)
        sub.set_defaults(fn=fn)
        sub.add_argument("--output", type=Path, required=True)
        if name == "freeze":
            sub.add_argument("--data", type=Path, required=True)
            sub.add_argument("--catalogue", type=Path, required=True)
            sub.add_argument("--probe", type=Path, action="append", required=True)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
