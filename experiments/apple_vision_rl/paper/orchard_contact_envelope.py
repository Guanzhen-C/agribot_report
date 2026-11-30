"""Compare signed geometry and learned capture bounds on whole unseen trees."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import orchard_baseline_consistent_contact_fit as earlier
from . import orchard_dense_contact_edges as dense
from . import orchard_preclose_contact as endpoint
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_contact_value import CORRIDOR_MM


SCHEMA = "heldout-paired-contact-envelope-v121"
FIXED, GLOBAL = "fixed_cylinder", "calibrated_cylinder"
PLAIN, PAIRED = "same_data_envelope", "paired_envelope"
V112 = ("same_data_center", "paired_center")
METHODS = (FIXED, GLOBAL, PLAIN, PAIRED, *V112)
EDGE_MM = (.38, .62)
GLOBAL_MM, LOCAL_MM = .24, .18
PAIR_WEIGHT, SHRINK_WEIGHT, STEPS = .5, .20, 180


def paired_rows(dataset):
    if dataset["schema"] != dense.SCHEMA:
        raise ValueError("Use only the audited dense physical receipt")
    rows = [r | dict(views=[r["features_by_baseline"][k] for k in ("short", "long")])
            for r in dataset["rows"] if r.get("features_by_baseline") and all(r["features_by_baseline"].values())]
    if (len(rows) != dataset["paired_closures"] or any(r["status"] != "usable" or type(r["contact"]) is not bool
            or not math.isfinite(r["physical_mm"]) for r in rows) or len({r["key"] for r in rows}) != len(rows)):
        raise ValueError("Each paired observation must have exactly one independently measured outcome")
    return rows


def folds(history, test):
    train_trees = {r["tree"] for r in history}
    test_trees = {r["tree"] for r in test}
    if train_trees & test_trees or len(test_trees) < 3:
        raise ValueError("All three held-out trees must have supported probes and be new to the training history")
    for tree in sorted(test_trees):
        yield tree, history + [r for r in test if r["tree"] != tree], [r for r in test if r["tree"] == tree]


def interval_probability(center, width, lower, upper):
    scale = math.sqrt(2.) * width
    return (.5 * (torch.erf((upper - center) / scale) - torch.erf((lower - center) / scale))).clamp(1e-5, 1. - 1e-5)


def geometry(width, center, bounds, transition=0.):
    scale = (width ** 2 + transition ** 2) ** .5
    return interval_probability(center, scale, bounds[..., 0], bounds[..., 1])


def global_bounds(position, contact, weight):
    base = torch.tensor([-CORRIDOR_MM, CORRIDOR_MM])
    params = torch.tensor([0., 0., -1.], requires_grad=True)
    opt = torch.optim.Adam([params], lr=.04)
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        move = GLOBAL_MM * params[:2].tanh()
        width = .02 + .23 * params[2].sigmoid()
        score = geometry(width, position, base + move)
        bce = nn.functional.binary_cross_entropy(score, contact, reduction="none")
        loss = bce.dot(weight) / weight.sum() + SHRINK_WEIGHT * move.square().mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return base + GLOBAL_MM * params[:2].tanh(), float(.02 + .23 * params[2].sigmoid())


def fit(rows, output):
    x, geo, y, contact, w, paired = earlier.batch(rows)
    if contact.min() == contact.max() or not paired.any():
        raise ValueError("Require both contact outcomes and physically paired training probes")
    bias = float(((y[:, None] - geo).mean(1) * w).sum() / w.sum())
    centers = geo + bias
    width = float((((centers - y[:, None]).square().mean(1) * w).sum() / w.sum()).sqrt().clamp(.08, 2.))
    bounds, transition = global_bounds(y, contact, w)
    weight = w[:, None, None]
    mean = (weight * x).mean(1).sum(0) / w.sum()
    scale = ((weight * (x - mean).square()).mean(1).sum(0) / w.sum()).sqrt().clamp(min=.12)
    features = ((x - mean) / scale).clamp(-5., 5.)
    output.mkdir()
    heads = {}
    for mode in (PLAIN, PAIRED):
        heads[mode] = []
        for seed in endpoint.SEEDS:
            torch.manual_seed(seed)
            net = endpoint.Endpoint().net
            opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.05)
            for _ in range(STEPS):
                opt.zero_grad(set_to_none=True)
                move = LOCAL_MM * net(features).tanh()
                score = geometry(width, centers, bounds + move, transition)
                bce = nn.functional.binary_cross_entropy(score, contact[:, None].expand_as(score), reduction="none")
                loss = ((bce + SHRINK_WEIGHT * move.square().mean(-1)).mean(1) * w).sum() / w.sum()
                if mode == PAIRED:
                    delta = nn.functional.smooth_l1_loss(move[paired, 0], move[paired, 1], reduction="none", beta=.10)
                    loss = loss + PAIR_WEIGHT * delta.mean(-1).dot(w[paired]) / w[paired].sum()
                loss.backward()
                opt.step()
            net.eval()
            heads[mode].append(net)
            np.savez_compressed(output / f"{mode}_{seed}.npz", mean=mean.numpy(), scale=scale.numpy(),
                                **{k: v.detach().numpy() for k, v in net.state_dict().items()})
    save(output / "fit.json", dict(ids=[r["key"] for r in rows], trees=sorted({r["tree"] for r in rows}),
         observations=len(rows) + int(paired.sum()), probe_count=len(rows), offset_bias_mm=bias,
         offset_sigma_mm=width, capture_bounds_mm=bounds.tolist(), transition_sigma_mm=transition))
    return heads, mean, scale, bias, width, bounds, transition


def predictions(views, fitted, center_reference):
    heads, mean, scale, bias, width, bounds, transition = fitted
    ref, rmean, rscale, rbias, _ = center_reference
    x = torch.tensor([v["x"] for v in views], dtype=torch.float32)
    geo = torch.tensor([v["cylinder_mm"] - v["pad_mm"] for v in views], dtype=torch.float32)
    center = geo + bias
    fixed = torch.tensor([-CORRIDOR_MM, CORRIDOR_MM])
    with torch.no_grad():
        s = {FIXED: geometry(width, center, fixed), GLOBAL: geometry(width, center, bounds, transition)}
        for mode, nets in heads.items():
            z = ((x - mean) / scale).clamp(-5., 5.)
            s[mode] = torch.stack([geometry(width, center, bounds + LOCAL_MM * net(z).tanh(), transition)
                                   for net in nets]).mean(0)
        for key, source in zip(V112, earlier.MODES, strict=True):
            z = ((x - rmean) / rscale).clamp(-5., 5.)
            s[key] = torch.stack([earlier.shift_net(net, z, geo + rbias)[2] for net in ref[source]]).mean(0)
    return [{k: float(s[k][i]) for k in METHODS} for i in range(len(views))]


def held_metrics(rows):
    if not rows:
        return None
    by_method = {}
    for key in METHODS:
        values = np.array([[s[key] for s in r["scores"]] for r in rows])
        target = np.array([[r["contact"]] for r in rows])
        by_method[key] = dict(brier=float(np.square(values - target).mean()),
                              accuracy=float(np.equal(values >= .5, target).mean()),
                              baseline_gap=float(np.abs(values[:, 0] - values[:, 1]).mean()))
    return dict(probes=len(rows), bilateral=sum(r["contact"] for r in rows), methods=by_method)


def measured_brackets(witness):
    result = {}
    for tree in sorted({r["tree"] for r in witness}):
        result[str(tree)] = {}
        for name, sign in (("negative", -1), ("positive", 1)):
            rows = [r for r in witness if r["tree"] == tree and sign * r["actual_mm"] >= 0.]
            hits = [abs(r["actual_mm"]) for r in rows if r["bilateral"]]
            misses = [abs(r["actual_mm"]) for r in rows if not r["bilateral"]]
            inner, outer = max(hits, default=None), min(misses, default=None)
            result[str(tree)][name] = dict(farthest_bilateral_mm=inner, nearest_partial_mm=outer,
                 nonmonotonic=inner is not None and outer is not None and inner >= outer)
    return result


def run(old, declared, paired, bank, output):
    torch.set_num_threads(2)
    path = bank / "verified_baselines.json"
    truth = bank / "verified_edge_witnesses.json"
    old_data, declaration, paired_data, dataset, witness = map(read, (old, declared, paired, path, truth))
    train, added = earlier.episodes(old_data, declaration, paired_data)
    new = paired_rows(dataset)
    keys = [r["key"] for r in train + added + new]
    if len(set(keys)) != len(keys) or {r["key"] for r in new} != {
            r["key"] for r in witness["rows"] if r["paired_features"]}:
        raise ValueError("Closed labels, paired images and original training keys must not be duplicated")
    signed = old_data["inputs"] | paired_data["inputs"] | dataset["inputs"] | witness["inputs"] | fingerprints([
        old, declared, paired, path, truth, Path(__file__), Path(earlier.__file__), Path(endpoint.__file__)])
    require_hashes(signed)
    runs = list(folds(train + added, new))
    output.mkdir(exist_ok=False, parents=True)
    plan = output / "plan.json"
    save(plan, dict(schema=SCHEMA, inputs=signed, edge_band_mm=EDGE_MM, methods=METHODS,
         global_shift_limit_mm=GLOBAL_MM, local_shift_limit_mm=LOCAL_MM, pair_weight=PAIR_WEIGHT, steps=STEPS,
         shrink_weight=SHRINK_WEIGHT, seeds=endpoint.SEEDS, folds=[dict(held=held, train=[r["key"] for r in source],
             test=[r["key"] for r in test]) for held, source, test in runs],
         scope="Train-only signed cylinder calibration and capture bounds; two early observations share one closure. "
               "No target pose, contact result, measured endpoint, tree ID or post-ramp slope is used at inference."))
    tables, groups = {}, {}
    for held, source, test in runs:
        folder = output / f"exclude_{held}"
        fit_result, ref = fit(source, folder), earlier.fit(source, folder / "center_reference")
        rows = [dict(key=r["key"], contact=r["contact"], actual_mm=r["physical_mm"],
                     scores=predictions(r["views"], fit_result, ref)) for r in test]
        groups[str(held)] = rows
        edges = [r for r in rows if EDGE_MM[0] <= abs(r["actual_mm"]) <= EDGE_MM[1]]
        tables[str(held)] = dict(all=held_metrics(rows), edge=held_metrics(edges))
    macro = {}
    for group in ("all", "edge"):
        selected = [r[group] for r in tables.values() if r[group] is not None]
        macro[group] = {k: {m: float(np.mean([r["methods"][k][m] for r in selected]))
            for m in ("brier", "accuracy", "baseline_gap")} for k in METHODS} if selected else None
    signed |= fingerprints([plan, *output.rglob("*.npz"), *output.rglob("fit.json")])
    require_hashes(signed)
    save(output / "verified_envelope.json", dict(schema=SCHEMA, inputs=signed, all_native_closures=len(witness["rows"]),
         paired_supported=len(new), unavailable_by_status=dict(Counter(r["status"] for r in dataset["rows"])),
         heldout=groups, per_tree=tables, macro=macro, physical_brackets=measured_brackets(witness["rows"]),
         scope="Held-out parked-probe calibration only; views averaged within a probe, then equal weight across trees. "
               "Boundary subset defined by measured absolute offset and used for evaluation only, not inference."))
    print(json.dumps(dict(probes=len(new), macro=macro, brackets=measured_brackets(witness["rows"]))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "declared", "paired", "bank", "output"):
        p.add_argument("--" + name, required=True, type=lambda s: Path(s).resolve())
    a = p.parse_args()
    run(a.old, a.declared, a.paired, a.bank, a.output)
