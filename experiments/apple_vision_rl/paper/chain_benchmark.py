"""Compare candidate selectors under equal planning budgets on a frozen cohort."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .catalog import file_hash
from .chain_learning import Scorer
from .chain_sweep import shoulder_in_base
from .chain_train import load_jobs


def follow_order(order, traces, budget):
    tested = order[:budget]
    calls, seconds = 0, 0.
    for trials, angle in enumerate(tested, start=1):
        row = traces[tuple(angle)]
        calls += row["planning_calls"]
        seconds += row["wall_sec"]
        if row["labels"] == [1, 1, 1, 1]:
            return dict(planned=True, checked=trials, calls=calls, summed_label_solver_sec=seconds)
    return dict(planned=False, checked=len(tested), calls=calls, summed_label_solver_sec=seconds)


def uniform_expectation(angles, traces, budget):
    """Exact expected outcome under a uniform ordering and early stopping."""
    rows = [traces[tuple(angle)] for angle in angles]
    passes = [row for row in rows if row["labels"] == [1, 1, 1, 1]]
    fails = [row for row in rows if row["labels"] != [1, 1, 1, 1]]
    count, good, bad = len(rows), len(passes), len(fails)
    cap = min(budget, count)
    prob, tested, calls, seconds = 0., 0., 0., 0.
    g_cost = sum(r["planning_calls"] for r in passes) / good if good else 0.
    b_cost = sum(r["planning_calls"] for r in fails) / bad if bad else 0.
    g_time = sum(r["wall_sec"] for r in passes) / good if good else 0.
    b_time = sum(r["wall_sec"] for r in fails) / bad if bad else 0.
    for previously_tested in range(min(cap, bad+1)):
        reached = math.comb(bad, previously_tested)/math.comb(count, previously_tested)
        remaining = count-previously_tested
        prob += reached*good/remaining
        tested += reached
        calls += reached*(good*g_cost+(bad-previously_tested)*b_cost)/remaining
        seconds += reached*(good*g_time+(bad-previously_tested)*b_time)/remaining
    return dict(planned=min(1., prob), checked=tested, calls=calls, summed_label_solver_sec=seconds)


def mean_and_ci(paired, reference, groups, seed):
    """Bootstrap actual paired station deltas, with whole trees as the sampling unit."""
    trees = defaultdict(list)
    for yes, old, tree in zip(paired, reference, groups, strict=True):
        trees[tree].append(float(yes)-float(old))
    n = len(trees)
    values = np.array([sum(xs) for xs in trees.values()])
    counts = np.array([len(xs) for xs in trees.values()])
    if not n:
        return dict(trees=0, delta=None, ci95=None)
    indices = np.random.default_rng(seed).integers(0, n, (2000, n))
    bootstrap = values[indices].sum(axis=1)/counts[indices].sum(axis=1)
    return dict(trees=n, delta=float(values.sum()/counts.sum()),
                ci95=np.quantile(bootstrap, [.025, .975]).tolist() if n > 1 else None)


def stable_seed(station, seed):
    return int.from_bytes(hashlib.sha256(f"{seed}:{station}".encode()).digest()[:4], "big")


def run(args):
    primary = json.loads((args.fit / "training.json").read_text())
    shoulder = None
    if calibration := primary.get("sweep_urdf"):
        file = Path(calibration["path"])
        if file_hash(file) != calibration["sha256"]:
            raise ValueError("The sweep feature calibration has changed")
        shoulder = shoulder_in_base(file)
    rows, stations, digest = load_jobs(args.dataset, shoulder, read_splits=(args.split,))
    if primary["protocol_sha256"] != digest or primary["pilot"]:
        raise ValueError("Budget comparison requires a non-pilot fit for this frozen cohort")
    selected = dict((key, station) for key, station in stations.items() if station["split"] == args.split)
    if not selected or not all(x["available"] for x in selected.values()):
        raise ValueError("The independent fold is incomplete")
    by_station = defaultdict(list)
    for row in rows:
        by_station[row["station"]].append(row)
    models = {}
    for key, variant in primary["variants"].items():
        weights = args.fit / f"{key}.npz"
        if file_hash(weights) != variant["weights_sha256"]:
            raise ValueError(f"The fitted weights changed: {key}")
        models[key] = Scorer(weights)
    order = {"fixed": {}, "random": {}, **{key: {} for key in models}}
    trace = {}
    for key in selected:
        record = json.loads((args.dataset / "records" / f"{key}.json").read_text())
        trace[key] = {tuple(row["angle"]): row for row in record["candidates"]}
        seen = by_station[key]
        # Share the same image-target association gate across all ranking methods.
        allowed = [row["angle"] for row in seen]
        order["fixed"][key] = allowed
        order["random"][key] = [allowed[i] for i in np.random.default_rng(stable_seed(key, args.seed)).permutation(len(allowed))]
        for name, model in models.items():
            features = "sweep_x" if model.sweep else "x"
            scores = model.score(np.stack([row[features] for row in seen])) if seen else []
            order[name][key] = [allowed[j] for j in sorted(range(len(scores)), key=lambda j: -scores[j])]
    summaries = {}
    for budget in args.budget:
        tested = {name: [follow_order(order[name][key], trace[key], budget) for key in selected] for name in order}
        tested["uniform_expectation"] = [uniform_expectation(order["fixed"][key], trace[key], budget) for key in selected]
        fixed = [row["planned"] for row in tested["fixed"]]
        uniform = [row["planned"] for row in tested["uniform_expectation"]]
        trees = [item["tree"] for item in selected.values()]
        summaries[str(budget)] = {name: dict(stations_plan_verified=sum(row["planned"] for row in trial),
            candidates_checked=sum(row["checked"] for row in trial), solver_calls=sum(row["calls"] for row in trial),
            summed_label_solver_sec=sum(row["summed_label_solver_sec"] for row in trial),
            vs_fixed=mean_and_ci([row["planned"] for row in trial], fixed, trees, args.seed),
            vs_uniform=mean_and_ci([row["planned"] for row in trial], uniform, trees, args.seed)) for name, trial in tested.items()}
    result = dict(protocol_sha256=digest, fitted_checkpoint_dir=str(args.fit.resolve()), fold=args.split, stations=len(selected),
                  stations_with_image_features=sum(bool(by_station[key]) for key in selected),
                  stations_with_complete_reference=sum(item["geometry_reachable"] for item in selected.values()),
                  note="Online-ranked offline MoveIt labels; not closed-loop or sensor execution latency",
                  summary=summaries)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"stations": result["stations"], "complete_reference": result["stations_with_complete_reference"],
                      "plan_verified_by_budget": {k: {m: x["stations_plan_verified"] for m, x in tests.items()}
                                                 for k, tests in summaries.items()}}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--fit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test_unseen_tree"), default="test_unseen_tree")
    parser.add_argument("--budget", type=int, nargs="+", default=[1, 3, 6])
    parser.add_argument("--seed", type=int, default=1121)
    args = parser.parse_args()
    if any(b < 1 for b in args.budget) or len(set(args.budget)) != len(args.budget):
        parser.error("Choose unique positive planning budgets")
    run(args)


if __name__ == "__main__":
    main()
