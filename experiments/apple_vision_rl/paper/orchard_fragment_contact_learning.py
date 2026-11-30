"""Fit pre-action reliability corrections against whole-tree physical holdouts."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import orchard_contact_envelope as risk
from . import orchard_fragment_geometry as fragment
from .approach_capture import fingerprints, require_hashes
from .contact_protocol import CLOSE_M
from .joint_stations import read, save


SCHEMA = "geometry-anchored-fragment-reliability-v134"
MARGINAL, SINGLE, PAIRED = "profile_marginal", "same_data_reliability", "paired_reliability"
METHODS = (*fragment.METHODS, MARGINAL, SINGLE, PAIRED)
T_GRID = (0., .001, .003, .01, .03)
STEPS = 180
PAD_MM = 1000.*CLOSE_M


def views(row, key):
    found = [row["profiles"][k]["available"][key] for k in fragment.VIEW_NAMES]
    return found if all(found) else None


def grouped_mean(values):
    return float(np.mean([np.mean(group) for group in values.values()]))


def bias_calibration(rows, method):
    by_tree = defaultdict(list)
    for r in rows:
        v = views(r, method)
        if v:
            by_tree[r["tree"]].extend(float(r["physical_mm"] - item["geometry"]["center_mm"]) for item in v)
    if len(by_tree) < 2:
        raise ValueError("Geometric calibration needs at least two training trees")
    bias = grouped_mean(by_tree)
    rmse = math.sqrt(grouped_mean({k: [(v-bias)**2 for v in a] for k, a in by_tree.items()}))
    return dict(bias_mm=bias, width_mm=max(.08, rmse), calibration_trees=sorted(by_tree))


def nominal(desc, calibrate, temp=0.):
    def prediction(v):
        center = v["center_mm"] + calibrate["bias_mm"]
        width = calibrate["width_mm"]
        half = v["radius_mm"]-PAD_MM
        return .5 * (math.erf((half-center)/(math.sqrt(2.)*width))-
                     math.erf((-half-center)/(math.sqrt(2.)*width)))
    values = desc["profile"]
    if not temp:
        return float(np.clip(prediction(values[0]), 1e-5, 1.-1e-5))
    weights = np.exp(-np.array([v["loss"] - values[0]["loss"] for v in values]) / temp)
    p = np.dot(weights, [prediction(v) for v in values])/weights.sum()
    return float(np.clip(p, 1e-5, 1.-1e-5))


def temperature(train, calibration):
    result = []
    for temp in T_GRID:
        error = defaultdict(list)
        for row in train:
            observe = views(row, fragment.ANCHORED)
            if observe:
                error[row["tree"]].extend((nominal(p, calibration, temp) - row["contact"])**2 for p in observe)
        result.append((grouped_mean(error), temp))
    return min(result)[1]


def tensors(observed, calibration):
    xx = torch.tensor([[v["x"] for v in result] for result in observed], dtype=torch.float32)
    c = torch.tensor([[v["geometry"]["center_mm"] for v in result] for result in observed], dtype=torch.float32)
    h = torch.tensor([[v["geometry"]["radius_mm"] for v in result] for result in observed], dtype=torch.float32)
    return xx, c + calibration["bias_mm"], h - PAD_MM


def net_scores(net, feats, center, half, width):
    delta, expand, scatter = net(feats).tanh().unbind(-1)
    result = center + .18*delta
    allowance = (half + .12*expand).clamp(min=.06)
    sigma = width*torch.exp(.65*scatter)
    score = risk.interval_probability(result, sigma, -allowance, allowance)
    return result, allowance, score, (delta.square()+expand.square()+scatter.square())


def train_modes(rows, calibration, out):
    supplied = [(r, v) for r in rows if (v := views(r, fragment.ANCHORED)) is not None]
    entries = [r for r, _ in supplied]
    if len({r["contact"] for r in entries}) != 2:
        raise ValueError("Need actual successful and failed training contacts")
    x, center, half = tensors([v for _, v in supplied], calibration)
    y = torch.tensor([r["physical_mm"] for r in entries], dtype=torch.float32)[:, None].expand_as(center)
    hit = torch.tensor([r["contact"] for r in entries], dtype=torch.float32)[:, None].expand_as(center)
    sizes = Counter(r["tree"] for r in entries)
    w = torch.tensor([1./sizes[r["tree"]] for r in entries], dtype=torch.float32)
    w /= w.sum()
    mean = (x.mean(1) * w[:, None]).sum(0)
    sigma = (((x - mean).square().mean(1) * w[:, None]).sum(0).sqrt()).clamp(min=.10)
    scaled = ((x - mean) / sigma).clamp(-5., 5.)
    result = {}
    out.mkdir()
    for name in (SINGLE, PAIRED):
        result[name] = []
        for seed in risk.endpoint.SEEDS:
            torch.manual_seed(seed)
            net = nn.Sequential(nn.Linear(x.shape[-1], 8), nn.Tanh(), nn.Linear(8, 3))
            nn.init.zeros_(net[-1].weight)
            nn.init.zeros_(net[-1].bias)
            opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.05)
            for _ in range(STEPS):
                opt.zero_grad(set_to_none=True)
                c, h, p, shrink = net_scores(net, scaled, center, half, calibration["width_mm"])
                err = nn.functional.smooth_l1_loss(c, y, beta=.12, reduction="none")
                bce = nn.functional.binary_cross_entropy(p, hit, reduction="none")
                loss = ((err + .50*bce + .025*shrink).mean(1) * w).sum()
                if name == PAIRED:
                    gap = sum(nn.functional.smooth_l1_loss(v[:, 0], v[:, 1], beta=.08, reduction="none") for v in (c, h))
                    loss = loss + .50*(w*gap).sum()
                loss.backward()
                opt.step()
            result[name].append(net.eval())
            np.savez_compressed(out / f"{name}_{seed}.npz", mean=mean.numpy(), scale=sigma.numpy(),
                                **{k: v.detach().numpy() for k, v in net.state_dict().items()})
    save(out / "trained_rows.json", dict(keys=[r["key"] for r in entries], trees=sorted(sizes)))
    return result, mean, sigma


def score(row, cal, temp, fitted):
    scores = {}
    for tag in fragment.METHODS:
        v = views(row, tag)
        scores[tag] = [nominal(p, cal[tag]) for p in v] if v else None
    seen = views(row, fragment.ANCHORED)
    scores[MARGINAL] = [nominal(p, cal[fragment.ANCHORED], temp) for p in seen] if seen else None
    for tag in (SINGLE, PAIRED):
        scores[tag] = None
    if seen:
        models, mean, span = fitted
        calib = cal[fragment.ANCHORED]
        x, center, half = tensors([seen], calib)
        with torch.no_grad():
            values = ((x-mean)/span).clamp(-5., 5.)
            for tag, ensemble in models.items():
                p = torch.stack([net_scores(net, values, center, half, calib["width_mm"])[2] for net in ensemble])
                scores[tag] = p.mean(0)[0].tolist()
    return scores


def summarise(rows, methods):
    output = {}
    for mode in methods:
        by_tree = defaultdict(list)
        for r in rows:
            p = r["scores"][mode]
            if p is None:
                continue
            y = r["contact"]
            by_tree[r["tree"]].append((np.mean([(s-y)**2 for s in p]), np.mean([(s >= .50) == y for s in p]), abs(p[0]-p[1])))
        count = sum(map(len, by_tree.values()))
        metric = np.mean([np.mean(v, axis=0) for v in by_tree.values()], axis=0).tolist() if count else [None]*3
        output[mode] = dict(eligible=len(rows), scored=count, trees=len(by_tree), brier=metric[0], accuracy=metric[1], baseline_gap=metric[2])
    return output


def run(source, out):
    torch.set_num_threads(2)
    data = read(source)
    if data["schema"] != fragment.SCHEMA:
        raise ValueError("Use the independently verified original camera and pad inputs")
    records = data["rows"]
    cohort = sorted({r["tree"] for r in records})
    signed = data["inputs"] | fingerprints([source, Path(__file__)])
    require_hashes(signed)
    out.mkdir(exist_ok=False, parents=True)
    lock = out / "plan.json"
    save(lock, dict(schema=SCHEMA, inputs=signed, holdouts=cohort, models=METHODS, fixed_steps=STEPS, fit_temperature=T_GRID,
         scope="Exploratory old-bank replay, with whole-tree train/test separation. Conditional comparison uses "
               "a common scored subset, while absent/missing outputs retain their original physical denominator."))
    scores = []
    for tree in cohort:
        prior = [r for r in records if r["tree"] != tree]
        cal = {m: bias_calibration(prior, m) for m in fragment.METHODS}
        t = temperature(prior, cal[fragment.ANCHORED])
        directory = out / f"exclude_{tree}"
        fit = train_modes(prior, cal[fragment.ANCHORED], directory)
        save(directory / "calibration.json", dict(geometry=cal, temperature=t))
        for r in records:
            if r["tree"] == tree:
                scores.append({k: r[k] for k in ("key", "tree", "contact", "legacy_supported", "source")} | dict(scores=score(r, cal, t, fit)))
    common = [r for r in scores if all(r["scores"].values())]
    weak = [r for r in scores if not r["legacy_supported"]]
    metrics = dict(all=summarise(scores, METHODS), common=summarise(common, METHODS), known_weak=summarise(weak, METHODS))
    signed |= fingerprints([lock, *out.rglob("*.npz"), *out.rglob("calibration.json"), *out.rglob("trained_rows.json")])
    require_hashes(signed)
    save(out / "verified_reliability.json", dict(schema=SCHEMA, inputs=signed, rows=scores, metrics=metrics,
          scope="No physical closes are created by replay and no live gate changes. A previously inspected weak "
                "case is developmental, even when its tree is held out from trainable parameters."))
    print(json.dumps(dict(closed=len(scores), common=len(common), weak=len(weak), metrics=metrics)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=lambda x: Path(x).resolve())
    p.add_argument("--output", required=True, type=lambda x: Path(x).resolve())
    a = p.parse_args()
    run(a.source, a.output)
