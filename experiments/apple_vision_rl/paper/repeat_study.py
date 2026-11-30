"""Train and compare harvest-chain scorers using repeated bounded solver requests."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .catalog import file_hash
from .chain_learning import REPEAT_SCHEMA, STAGES, Scorer, validate_labels
from .chain_sweep import SCHEMA, shoulder_in_base
from .chain_train import SweepModel, load_jobs


VARIANTS = ("single_chain", "repeat_flat", "repeat_chain", "repeat_listwise")
FOLDS = ("train", "validation", "test_unseen_tree")
BUDGETS = (1, 3, 6)


def read(path):
    return json.loads(path.read_text())


def save_new(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def validate_probes(probes, angles, rounds):
    lookup = {tuple(a): i for i, a in enumerate(angles)}
    shape = (rounds, len(angles))
    labels = np.full((*shape, len(STAGES)), -2, dtype=np.int8)
    cost = np.full(shape, np.nan)
    orders = np.full(shape, -1, dtype=int)
    for probe in probes:
        i, j = probe["round"], lookup[tuple(probe["angle"])]
        if not 0 <= i < rounds or labels[i, j, 0] != -2:
            raise ValueError("Duplicate or unexpected repeat")
        labels[i, j] = validate_labels(probe["labels"])
        cost[i, j] = probe["wall_sec"]
        orders[i, j] = probe["order"]
    if (np.any(labels == -2) or not np.isfinite(cost).all() or np.any(cost < 0) or
            np.any(np.sort(orders, axis=1) != np.arange(len(angles)))):
        raise ValueError("Incomplete repeated planning outcomes")
    return labels, cost


def load_groups(root, urdf, splits):
    protocol_path = root / "protocol.json"
    protocol = read(protocol_path)
    if protocol["schema"] != REPEAT_SCHEMA or protocol["method"] != "fixed_stowed_state":
        raise ValueError("Not a repeated stowed-state cohort")
    source = Path(protocol["dataset"])
    original = read(source / "protocol.json")
    if original["angles"] != protocol["angles"] or original["catalog_sha256"] != protocol["catalog_sha256"]:
        raise ValueError("The repeated input directions do not match the RGB-D reference")
    rows, stations, sha = load_jobs(source, shoulder_in_base(urdf), read_splits=splits)
    if sha != protocol["source_sha256"]:
        raise ValueError("Frozen RGB-D station protocol has changed")
    files = {str(p): file_hash(p) for p in (protocol_path, source / "protocol.json", urdf)}
    by_station = defaultdict(dict)
    for row in rows:
        by_station[row["station"]][tuple(row["angle"])] = row["sweep_x"]
    groups = []
    for job in protocol["jobs"]:
        if job["split"] not in splits:
            continue
        key = job["id"]
        record, src = root / "records" / f"{key}.json", source / "records" / f"{key}.json"
        repeated = read(record)
        if not stations[key]["available"] or any(repeated[k] != job[k] for k in job):
            raise ValueError(f"Station geometry or frozen results are missing: {key}")
        y, cost = validate_probes(repeated["probes"], protocol["angles"], protocol["rounds"])
        x = by_station[key]
        if x and set(x) != {tuple(a) for a in protocol["angles"]}:
            raise ValueError(f"Feature rows do not match the fixed angle set: {key}")
        for path in (record, src, *([src.with_suffix(".npz")] if x else [])):
            files[str(path)] = file_hash(path)
        groups.append(dict(id=key, tree=job["tree"], split=job["split"], x=(
            np.stack([x[tuple(a)] for a in protocol["angles"]]) if x else None), y=y, cost=cost))
    if not groups or any(not any(g["split"] == fold for g in groups) for fold in splits):
        raise ValueError("A requested repeat split is empty")
    return groups, protocol, files


def training_loss(logits, observations, variant):
    # Shapes: stations, angles, stages, versus stations, rounds, angles, stages.
    ys = observations[:, :1] if variant == "single_chain" else observations
    complete = (ys == 1).all(dim=-1).float().mean(dim=1)
    if variant == "repeat_flat":
        return F.binary_cross_entropy_with_logits(logits[..., 0], complete)
    attempted = (ys >= 0).sum(dim=1)
    succeeded = (ys == 1).sum(dim=1)
    observed = attempted.sum(dim=(0, 1))
    masked_nll = F.softplus(logits)*attempted-logits*succeeded
    liability = (masked_nll.sum(dim=(0, 1))/observed.clamp_min(1))[observed > 0].mean()
    if variant != "repeat_listwise":
        return liability
    groups = (complete.sum(dim=1) > 0) & (complete.max(dim=1).values > complete.min(dim=1).values)
    if not groups.any():
        return liability
    targets = complete[groups]
    targets = targets/targets.sum(dim=1, keepdim=True)
    scores = F.logsigmoid(logits[groups]).sum(dim=-1)
    return liability-.35*(targets*F.log_softmax(scores/.65, dim=1)).sum(dim=1).mean()


def outcomes(labels, seconds, order, budget):
    """Each scored angle uses one fresh result from this round; no oracle reordering."""
    full = np.all(labels == 1, axis=-1)
    visits = np.zeros(len(full), dtype=int)
    verified = np.zeros(len(full), dtype=bool)
    used = np.zeros(len(full))
    for index in order[:budget]:
        active = ~verified
        visits += active
        used += seconds[:, index]*active
        verified |= full[:, index]
    return verified, visits, used


def tree_interval(groups, scores, baseline, seed):
    by_tree = defaultdict(list)
    for g, a, b in zip(groups, scores, baseline, strict=True):
        by_tree[g["tree"]].append(float(np.mean(a.astype(float)-b.astype(float))))
    differences = np.array([np.mean(items) for items in by_tree.values()])
    replicates = np.random.default_rng(seed).choice(differences, (2000, len(differences)), replace=True).mean(axis=1)
    return dict(trees=len(differences), mean=float(differences.mean()),
                ci95=np.quantile(replicates, [.025, .975]).tolist())


def compare(groups, predictors, seed):
    stats, probes = {}, {}
    traces = {g["id"]: dict(tree=g["tree"], rgbd=g["x"] is not None, methods={}) for g in groups}
    for name, predict in predictors.items():
        finals = {budget: [] for budget in BUDGETS}
        brier, observed = 0., 0
        for g in groups:
            y, cost = g["y"], g["cost"]
            scores = None
            if g["x"] is None:
                order = []
            elif predict is None:
                order = range(y.shape[1])
            else:
                scores = predict(g["x"])
                order = np.argsort(-scores, kind="stable")
                brier += float(np.square(scores[None, :]-np.all(y == 1, axis=-1)).sum())
                observed += y.shape[0]*y.shape[1]
            trace = dict(order=list(map(int, order)), scores=scores.tolist() if scores is not None else None,
                         verified_by_budget={})
            for budget in BUDGETS:
                result = outcomes(y, cost, order, budget)
                finals[budget].append(result)
                trace["verified_by_budget"][str(budget)] = result[0].tolist()
            traces[g["id"]]["methods"][name] = trace
        probes[name] = {budget: [r[0] for r in records] for budget, records in finals.items()}
        stats[name] = dict(brier=brier/observed if observed else None, by_budget={str(budget): dict(
            verified=int(sum(r[0].sum() for r in records)), invocations=int(sum(r[1].sum() for r in records)),
            wall_sec=float(sum(r[2].sum() for r in records))) for budget, records in finals.items()})
    for name, stats_row in stats.items():
        for budget in BUDGETS:
            stats_row["by_budget"][str(budget)]["vs_single_chain"] = tree_interval(
                groups, probes[name][budget], probes["single_chain"][budget], seed)
    total = sum(len(g["y"]) for g in groups)
    full = [np.all(g["y"] == 1, axis=-1) for g in groups]
    return dict(stations=len(groups), trees=len({g["tree"] for g in groups}), station_rounds=total,
                stations_with_image=sum(g["x"] is not None for g in groups),
                possible_with_all_angles=sum(int(a.any(axis=1).sum()) for a in full),
                varying_directions=sum(int((a.any(axis=0) & ~a.all(axis=0)).sum()) for a in full),
                methods=stats, station_traces=traces)


def make_predictors(paths):
    return {"fixed": None, **{name: Scorer(path).score for name, path in paths.items()}}


def fit(args):
    groups, protocol, sources = load_groups(args.repeats.resolve(), args.urdf.resolve(), FOLDS[:2])
    trees = {g["tree"] for g in groups if g["split"] == "train"}
    for job in protocol["jobs"]:
        if job["tree"] in trees and job["split"] != "train":
            raise ValueError("Repeat training overlaps a non-training tree")
    train = [g for g in groups if g["split"] == "train" and g["x"] is not None]
    if not train:
        raise ValueError("No training stations with a valid RGB-D observation")
    x = torch.from_numpy(np.stack([g["x"] for g in train]))
    y = torch.from_numpy(np.stack([g["y"] for g in train]))
    if not (y == 1).all(dim=-1).any() or not (y == 0).any():
        raise ValueError("Repeated fitting needs both complete and incomplete plans")
    if not (y[:, 0] == 1).all(dim=-1).any():
        raise ValueError("The single-draw control lacks positive labels")
    args.output.mkdir(parents=True, exist_ok=False)
    variants = {}
    for mode in VARIANTS:
        torch.manual_seed(args.seed)
        model = SweepModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.01)
        for _ in range(args.epochs):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x.flatten(0, 1)).reshape(*x.shape[:2], len(STAGES))
            loss = training_loss(logits, y, mode)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss: {mode}")
            loss.backward()
            optimizer.step()
        path = args.output / f"{mode}.npz"
        np.savez_compressed(path, schema=SCHEMA, angles=protocol["angles"], method="flat" if mode == "repeat_flat" else "chain",
                            **{k: v.detach().numpy() for k, v in model.state_dict().items()})
        variants[mode] = dict(file=path.name, sha256=file_hash(path), loss=float(loss.detach()))
    predictors = make_predictors({name: args.output / row["file"] for name, row in variants.items()})
    val = compare([g for g in groups if g["split"] == "validation"], predictors, args.seed)
    summary = dict(input_sha256=sources, training_trees=sorted(trees), seeds=[args.seed], epochs=args.epochs,
                   validation_trees=sorted({g["tree"] for g in groups if g["split"] == "validation"}),
                   repeat_protocol_sha256=file_hash(args.repeats / "protocol.json"), variants=variants,
                   observed_train_chains=int(y.shape[0]*y.shape[1]*y.shape[2]),
                   successful_train_chains=int((y == 1).all(dim=-1).sum()), validation=val)
    save_new(args.output / "training.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("input_sha256", "validation")} |
                     {"validation": {k: v for k, v in val.items() if k != "station_traces"}}), flush=True)


def evaluate(args):
    fit_file = args.fit / "training.json"
    fitted = read(fit_file)
    for path, digest in fitted["input_sha256"].items():
        if file_hash(Path(path)) != digest:
            raise ValueError(f"A frozen training/input record changed: {path}")
    groups, protocol, inputs = load_groups(args.repeats.resolve(), args.urdf.resolve(), ("test_unseen_tree",))
    frozen_protocol, = [Path(p) for p, sha in fitted["input_sha256"].items() if sha == fitted["repeat_protocol_sha256"]]
    train_protocol = read(frozen_protocol)
    if any(protocol[key] != train_protocol[key] for key in ("angles", "ik_sec", "plan_sec", "rounds")):
        raise ValueError("The evaluation does not share the frozen direction and planning budgets")
    fitted_trees = set(fitted["training_trees"]) | set(fitted["validation_trees"])
    if (args.urdf.resolve().as_posix() not in fitted["input_sha256"] or
            {g["tree"] for g in groups} & fitted_trees):
        raise ValueError("Test trees or arm calibration do not match the registration")
    paths = {}
    for name, row in fitted["variants"].items():
        path = args.fit / row["file"]
        if file_hash(path) != row["sha256"] or Scorer(path).angles != protocol["angles"]:
            raise ValueError("Frozen model or angle budget changed")
        paths[name] = path
    reference = None
    if args.reference:
        reference = args.reference.resolve()
        if Scorer(reference).angles != protocol["angles"]:
            raise ValueError("The external reference does not share the same angles")
        paths["previous_fit_reference"] = reference
    report = compare(groups, make_predictors(paths), fitted["seeds"][0])
    report.update(fit_sha256=file_hash(fit_file), input_sha256=inputs,
                  angles=protocol["angles"], endpoint="Complete plan within fixed angle-check count, not a physical harvest")
    if reference:
        report["reference"] = dict(path=str(reference), sha256=file_hash(reference),
                                   note="Archived comparator trained with a different data budget")
    save_new(args.output, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("input_sha256", "station_traces")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cases = parser.add_subparsers(dest="command", required=True)
    for action in ("fit", "evaluate"):
        step = cases.add_parser(action)
        for name in ("repeats", "urdf", "output"):
            step.add_argument("--"+name, type=Path, required=True)
        if action == "fit":
            step.add_argument("--epochs", type=int, default=150)
            step.add_argument("--seed", type=int, default=391)
        else:
            step.add_argument("--fit", type=Path, required=True)
            step.add_argument("--reference", type=Path, help="Optional archived model trained separately")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.command == "fit":
        if not 1 <= args.epochs <= 1000 or args.seed < 0:
            parser.error("Invalid fixed training budget")
        fit(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
