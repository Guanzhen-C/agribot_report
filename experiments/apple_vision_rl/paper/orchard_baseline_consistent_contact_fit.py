"""Fit contact residuals with optional agreement across pre-action camera baselines."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import orchard_native_rank_disagreement as challenge
from . import orchard_paired_baseline_contact_bank as acquisition
from . import orchard_preclose_contact as model
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_contact_value import CORRIDOR_MM, physical_probability


SCHEMA = "physical-pair-baseline-consistency-v112"
PLAIN, CONSISTENT, CYLINDER = "same_data", "paired_center", "signed_cylinder"
MODES = (PLAIN, CONSISTENT)
METHODS = (challenge.CONTACT, CYLINDER, *MODES)
PAIR_WEIGHT = .5


def episodes(corpus, declared, observed):
    if observed["schema"] != acquisition.STUDY:
        raise ValueError("Only admit the separately audited physical probe bank")
    old = [r | dict(views=[r["features"]]) for r in corpus["rows"] if r["key"] in declared["keys"]]
    if len(old) != len(declared["keys"]) or any(not r["features"] for r in old):
        raise ValueError("Use the exact original comparator's training data")
    new = [r | dict(views=[r["features_by_baseline"][k] for k in ("short", "long")]) for r in observed["rows"]
           if r.get("features_by_baseline") and all(r["features_by_baseline"].values())]
    if (len(new) != observed["paired_closures"] or {r["tree"] for r in old} & {r["tree"] for r in new} or
            any(type(r["contact"]) is not bool for r in new + old) or
            len({r["key"] for r in new + old}) != len(new) + len(old)):
        raise ValueError("One physical target per unique closed probe and no tree leakage")
    return old, new


def weights(rows):
    count = Counter(r["tree"] for r in rows)
    return torch.tensor([1. / count[r["tree"]] for r in rows], dtype=torch.float32)


def batch(rows):
    def aligned(values):
        return [values[0], values[-1]]

    samples = [aligned(r["views"]) for r in rows]
    x = torch.tensor([[v["x"] for v in pair] for pair in samples], dtype=torch.float32)
    geo = torch.tensor([[v["cylinder_mm"] - v["pad_mm"] for v in pair] for pair in samples], dtype=torch.float32)
    y = torch.tensor([r["physical_mm"] for r in rows], dtype=torch.float32)
    hit = torch.tensor([r["contact"] for r in rows], dtype=torch.float32)
    return x, geo, y, hit, weights(rows), torch.tensor([len(r["views"]) == 2 for r in rows])


def shift_net(net, x, prior):
    delta, width = net(x).unbind(dim=-1)
    center = prior + .80 * delta.tanh()
    sigma = .08 + .92 * (width - 1.4).sigmoid()
    return center, sigma, model.probability(center, sigma, torch.full_like(center, CORRIDOR_MM))


def fit(rows, destination):
    x, geo, y, hit, w, paired = batch(rows)
    if paired.sum() == 0 or hit.min() == hit.max():
        raise ValueError("Mixed actual contact outcomes and new paired scenes are required")
    signed = (y[:, None] - geo).mean(1)
    bias = float(signed.dot(w) / w.sum())
    error = geo + bias - y[:, None]
    width = float(((error.square().mean(1).dot(w) / w.sum()).sqrt()).clamp(.08, 2.))
    weight = w[:, None, None]
    mean = (weight * x).mean(1).sum(0) / w.sum()
    scale = ((weight * (x - mean).square()).mean(1).sum(0) / w.sum()).sqrt().clamp(min=.12)
    x = ((x - mean) / scale).clamp(-5., 5.)
    target = y[:, None].expand_as(geo)
    verdict = hit[:, None].expand_as(geo)
    prior = geo + bias
    destination.mkdir()
    models = {}
    for name in MODES:
        models[name] = []
        for seed in model.SEEDS:
            torch.manual_seed(seed)
            net = model.Endpoint().net
            opt = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.05)
            for _ in range(model.N_STEPS):
                opt.zero_grad(set_to_none=True)
                ctr, sd, score = shift_net(net, x, prior)
                signed_loss = nn.functional.smooth_l1_loss(ctr, target, reduction="none", beta=.25)
                nll = sd.log() + .5 * ((ctr - target) / sd).square()
                bce = nn.functional.binary_cross_entropy(score, verdict, reduction="none")
                loss = ((signed_loss + .15 * nll + .50 * bce).mean(1) * w).sum() / w.sum()
                if name == CONSISTENT:
                    delta = nn.functional.smooth_l1_loss(ctr[paired, 0], ctr[paired, 1], reduction="none", beta=.10)
                    loss = loss + PAIR_WEIGHT * delta.dot(w[paired]) / w[paired].sum()
                loss.backward()
                opt.step()
            net.eval()
            models[name].append(net)
            np.savez_compressed(destination / f"{name}_{seed}.npz", mean=mean.numpy(), scale=scale.numpy(),
                                **{k: v.detach().numpy() for k, v in net.state_dict().items()})
    save(destination / "fit.json", dict(bias_mm=bias, width_mm=width, trees=sorted({r["tree"] for r in rows}),
         ids=[r["key"] for r in rows], independently_labeled=len(rows), paired=int(paired.sum()),
         seeds=list(model.SEEDS), pair_weight=PAIR_WEIGHT))
    return models, mean, scale, bias, width


def score(x, fitted, original):
    heads, mean, scale, bias, width = fitted
    features = x["features"]
    geo = features["cylinder_mm"] - features["pad_mm"] + bias
    cube = ((torch.tensor([features["x"]], dtype=torch.float32) - mean) / scale).clamp(-5., 5.)
    prior = torch.tensor([geo], dtype=torch.float32)
    old = [model.predict([x], w, "contact", calibrated=True)[0] for w in original["contact"]]
    result = {challenge.CONTACT: dict(center_mm=float(np.mean([v["center_mm"] for v in old])),
                                      score=float(np.mean([v["score"] for v in old]))),
              CYLINDER: dict(center_mm=geo, score=physical_probability(geo, width))}
    with torch.no_grad():
        for k in MODES:
            c, _, p = np.mean([[center.item(), sigma.item(), chance.item()] for center, sigma, chance in
                                (shift_net(net, cube, prior) for net in heads[k])], axis=0)
            result[k] = dict(center_mm=float(c), score=float(p))
    return result


def per_tree(results):
    result = {}
    for method in METHODS:
        tree_stats = []
        for rows in results.values():
            group = []
            for r in rows:
                short, long = [v[method] for v in r["observations"]]
                group.append([(sum((v["score"] - r["contact"]) ** 2 for v in (short, long)) / 2.),
                              (sum(abs(v["center_mm"] - r["physical_mm"]) for v in (short, long)) / 2.),
                              abs(short["center_mm"] - long["center_mm"])])
            tree_stats.append(np.mean(group, axis=0))
        brier, mae, gap = map(float, np.mean(tree_stats, axis=0))
        result[method] = dict(brier=brier, center_mae_mm=mae, baseline_center_gap_mm=gap)
    return result


def run(old, data, task, output):
    torch.set_num_threads(2)
    before, new, roster = map(read, (old, data, task / "roster.json"))
    job = task / roster["cases"][0]["id"] / "protocol.json"
    cfg = read(job)
    declaration = Path(cfg["model_config"])
    declared = read(declaration)
    train, added = episodes(before, declared, new)
    new_trees = sorted({r["tree"] for r in added})
    if len(new_trees) < 2 or ({r["tree"] for r in train + added} & {r["tree"] for r in roster["cases"]}):
        raise ValueError("At least two supported new trees and a disjoint native challenge are necessary")
    signed = before["inputs"] | new["inputs"] | roster["inputs"] | cfg["inputs"] | fingerprints([
        old, data, task / "roster.json", job, declaration, Path(__file__), Path(model.__file__)])
    require_hashes(signed)
    reference, _ = challenge.LIVE.weights(cfg)
    output.mkdir(exist_ok=False, parents=True)
    plan = output / "plan.json"
    save(plan, dict(schema=SCHEMA, old=declared["keys"], new=[r["key"] for r in added], new_trees=new_trees,
         architecture="Identical small V91 residual head around a signed, train-only cylinder calibration",
         pair_weight=PAIR_WEIGHT, inputs=signed,
         scope="Hold out whole new trees for both fitted variants using identical physical probes. "
               "All native challenge data are excluded from fitting. No runtime control."))
    groups = {}
    for held in new_trees:
        fitted = fit(train + [r for r in added if r["tree"] != held], output / f"exclude_{held}")
        groups[held] = [dict(key=r["key"], contact=r["contact"], physical_mm=r["physical_mm"],
                        observations=[score(dict(features=v), fitted, reference) for v in r["views"]])
                        for r in added if r["tree"] == held]
    metrics = per_tree(groups)
    final = fit(train + added, output / "native_replay")
    native, paired = (task / "verified_native.json", task / "verified.json")
    n, p = map(read, (native, paired))
    if n["pending"] or p["pending"]:
        raise ValueError("Replay the complete challenge, not a favourable prefix")
    episodes_by_id = {r["id"]: r for r in n["rows"]}
    shadows = []
    for group in p["pairs"]:
        accepted = {r["action"]: r["contact"] for r in group["rows"]} if group["both_contacts_observed"] else {}
        for r in group["rows"]:
            d = episodes_by_id[r["id"]].get("decision")
            if not d or any(not v["features"] for v in d["candidates"]):
                continue
            values = [score(c, final, reference) for c in d["candidates"]]
            rows = {}
            for policy in METHODS:
                v = [f[policy]["score"] for f in values]
                selected = int(np.argmax(v)) if abs(v[0] - v[1]) > 1e-6 else None
                rows[policy] = dict(option=selected, score=v, observed_contact=accepted.get(selected))
            shadows.append(dict(park=group["park"], id=r["id"], matched=bool(accepted), scoring=rows))
    signed |= n["inputs"] | p["inputs"] | fingerprints([plan, native, paired, *output.glob("*/*.npz"), *output.glob("*/fit.json")])
    require_hashes(signed)
    save(output / "verified_fit.json", dict(schema=SCHEMA, inputs=signed, labels=len(new["rows"]),
         supported_paired=len(added), heldout=groups, metrics=metrics, native_shadows=shadows,
         scope="Offline whole-tree probe evaluation and fixed native replay, not a new loaded harvest "
               "or an independent estimate of orchard success rates."))
    print(json.dumps(dict(metrics=metrics, labels=len(added), native=[{r["id"]: {
          k: a["option"] for k, a in r["scoring"].items()}} for r in shadows])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "data", "task", "output"):
        p.add_argument("--" + k, required=True, type=lambda s: Path(s).resolve())
    a = p.parse_args()
    run(a.old, a.data, a.task, a.output)
