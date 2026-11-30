"""Compare learned reliability corrections with geometry-preserving calibration."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import orchard_fragment_contact_learning as model
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session


SCHEMA = "selective-shape-confidence-calibration-v136"
GLOBAL, LINEAR, SELECTIVE = "global_calibration", "linear_reliability", "selective_reliability"
LEARNED = (GLOBAL, LINEAR, SELECTIVE)
LEGACY = "prior_unregularized_v125"


def uncertainty(item, calibration, temperature):
    """Make the residual small when independently fitted geometries agree."""
    profile = item["profile"]
    p = np.array([model.nominal(dict(profile=[candidate]), calibration) for candidate in profile])
    loss = np.array([candidate["loss"] for candidate in profile])
    # Use a nonzero physical hypothesis tolerance when the point-estimate fit wins training.
    tau = max(.001, temperature)
    w = np.exp(-(loss-loss.min()) / tau)
    w /= w.sum()
    center = float(p[0])
    variation = float(np.sqrt(np.dot(w, (p-center)**2)))
    ambiguity = max(4.*center*(1.-center), 4.*variation)
    if item["full_axes"] == 1:
        ambiguity = max(ambiguity, .50)
    return min(1., ambiguity)


class Global(nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = nn.Parameter(torch.zeros(3))

    def forward(self, x):
        return self.offset.expand(*x.shape[:-1], 3)


def predictor(kind, features):
    if kind == GLOBAL:
        return Global()
    if kind == LINEAR:
        net = nn.Linear(features, 3)
    elif kind == SELECTIVE:
        net = nn.Sequential(nn.Linear(features, 8), nn.Tanh(), nn.Linear(8, 3))
    else:
        raise ValueError("Use the registered calibration architectures")
    final = net if kind == LINEAR else net[-1]
    nn.init.zeros_(final.weight)
    nn.init.zeros_(final.bias)
    return net


def bounded(net, x, center, half, width, gate):
    deviations = net(x).tanh()
    delta, expand, scatter = (deviations * gate[..., None]).unbind(-1)
    mu = center + .18*delta
    margin = (half + .12*expand).clamp(min=.06)
    sigma = width*torch.exp(.65*scatter)
    score = model.risk.interval_probability(mu, sigma, -margin, margin)
    return mu, margin, score, deviations.square().sum(-1)


def prepare(rows, out):
    calibration = model.bias_calibration(rows, model.fragment.ANCHORED)
    temp = model.temperature(rows, calibration)
    good = [(r, observed) for r in rows if (observed := model.views(r, model.fragment.ANCHORED))]
    records, observations = zip(*good, strict=True)
    x, center, half = model.tensors(observations, calibration)
    gate = torch.tensor([[uncertainty(v, calibration, temp) for v in row] for row in observations], dtype=torch.float32)
    counts = Counter(r["tree"] for r in records)
    weight = torch.tensor([1./counts[r["tree"]] for r in records], dtype=torch.float32)
    weight /= weight.sum()
    mean = (x.mean(1) * weight[:, None]).sum(0)
    scale = (((x-mean).square().mean(1)*weight[:, None]).sum(0).sqrt()).clamp(min=.10)
    target = torch.tensor([r["physical_mm"] for r in records], dtype=torch.float32)[:, None].expand_as(center)
    contact = torch.tensor([r["contact"] for r in records], dtype=torch.float32)[:, None].expand_as(center)
    if len(set(r["contact"] for r in records)) != 2:
        raise ValueError("Require actually observed positive and negative contacts")
    normalized = ((x - mean)/scale).clamp(-5., 5.)
    fitted = {}
    out.mkdir()
    for mode in LEARNED:
        fitted[mode] = []
        for seed in model.risk.endpoint.SEEDS:
            torch.manual_seed(seed)
            net = predictor(mode, x.shape[-1])
            optimizer = torch.optim.AdamW(net.parameters(), lr=.004, weight_decay=.05)
            gate_value = gate if mode == SELECTIVE else torch.ones_like(gate)
            for _ in range(model.STEPS):
                optimizer.zero_grad(set_to_none=True)
                u, h, p, penalty = bounded(net, normalized, center, half, calibration["width_mm"], gate_value)
                err = nn.functional.smooth_l1_loss(u, target, beta=.12, reduction="none")
                bce = nn.functional.binary_cross_entropy(p, contact, reduction="none")
                pairs = sum(nn.functional.smooth_l1_loss(a[:, 0], a[:, 1], beta=.08, reduction="none") for a in (u, h))
                loss = (weight*((err + .50*bce + .025*penalty).mean(1) + .50*pairs)).sum()
                loss.backward()
                optimizer.step()
            fitted[mode].append(net.eval())
            np.savez_compressed(out / f"{mode}_{seed}.npz", mean=mean.numpy(), scale=scale.numpy(),
                                **{k: v.detach().numpy() for k, v in net.state_dict().items()})
    save(out / "calibration.json", dict(geometry=calibration, temperature=temp, trees=sorted(counts), rows=[r["key"] for r in records]))
    return calibration, temp, mean, scale, fitted


def score(observations, fixed):
    if not observations:
        return {k: None for k in LEARNED}, []
    calibration, temp, mean, scale, parameters = fixed
    x, center, half = model.tensors([observations], calibration)
    z = ((x-mean)/scale).clamp(-5., 5.)
    values = [uncertainty(v, calibration, temp) for v in observations]
    gate = torch.tensor([values], dtype=torch.float32)
    estimated = {}
    with torch.no_grad():
        for k, nets in parameters.items():
            weight = gate if k == SELECTIVE else torch.ones_like(gate)
            pred = torch.stack([bounded(n, z, center, half, calibration["width_mm"], weight)[2] for n in nets])
            estimated[k] = pred.mean(0)[0].tolist()
    return estimated, values


def read_fitted(path):
    info = read(path / "calibration.json")
    result, normal = {}, None
    for kind in LEARNED:
        result[kind] = []
        for seed in model.risk.endpoint.SEEDS:
            with np.load(path / f"{kind}_{seed}.npz", allow_pickle=False) as f:
                stats = tuple(torch.from_numpy(f[k]) for k in ("mean", "scale"))
                net = predictor(kind, len(stats[0]))
                net.load_state_dict({k: torch.from_numpy(f[k]) for k in net.state_dict()})
            if normal is None:
                normal = stats
            elif any(not torch.equal(a, b) for a, b in zip(normal, stats, strict=True)):
                raise ValueError("Physical ablations must have identical training normalization")
            result[kind].append(net.eval())
    return info["geometry"], info["temperature"], *normal, result


def compare(source, prior, reference, roster, out):
    torch.set_num_threads(2)
    bank, fitted, old, mobile = map(read, (source, prior, reference, roster))
    if bank["schema"] != model.fragment.SCHEMA or fitted["schema"] != model.SCHEMA:
        raise ValueError("Use the registered archived physical cohorts, not replayed fragments as truth")
    earlier = {r["key"]: r for r in fitted["rows"]}
    prior_shape = {r["id"]: (int(tree), r) for tree, rows in old["known_tree_unbiased_radius"].items() for r in rows}
    records = bank["rows"]
    by_key = {r["key"]: r for r in records}
    order = sorted({r["tree"] for r in records})
    tested = {r["tree"] for r in mobile["cases"]}
    if (set(by_key) != set(earlier) or set(order) & tested or set(prior_shape) - set(by_key) or
            any(r["contact"] != earlier[r["key"]]["contact"] for r in records)):
        raise ValueError("Retain exactly the original labels and disjoint tree ids")
    signed = bank["inputs"] | fitted["inputs"] | old["inputs"] | fingerprints([source, prior, reference, roster, Path(__file__)])
    require_hashes(signed)
    out.mkdir(exist_ok=False, parents=True)
    plan = out / "plan.json"
    save(plan, dict(schema=SCHEMA, inputs=signed, heldout_trees=order, legacy_subset=sorted(prior_shape), native_without_fitting=sorted(tested),
         architectures=LEARNED, scope="Development-only whole-tree comparison. All controls get the same "
         "profile input, physical pad labels, objective and correction limits. The selective head attenuates "
         "corrections when the physical candidates agree."))
    all_ = []
    for tree in order:
        train = [r for r in records if r["tree"] != tree]
        fixed = prepare(train, out / f"exclude_{tree}")
        for r in records:
            if r["tree"] != tree:
                continue
            k = r["key"]
            corrected, gates = score(model.views(r, model.fragment.ANCHORED), fixed)
            method = earlier[k]["scores"] | corrected
            if k in prior_shape:
                original_tree, orig = prior_shape[k]
                if (original_tree, orig["contact"]) != (tree, r["contact"]):
                    raise ValueError("The original strong geometric comparison describes a different closure")
                method[LEGACY] = orig["scores"]
            all_.append(dict(key=k, tree=tree, contact=r["contact"], scores=method, gate=gates,
                             legacy_supported=r["legacy_supported"]))
    same = [r for r in all_ if r["key"] in prior_shape]
    common = [r for r in all_ if all(r["scores"][k] is not None for k in (*LEARNED, *model.METHODS))]
    alt = (*model.METHODS, *LEARNED)
    summaries = dict(common=model.summarise(common, alt), legacy_subset=model.summarise(same, (*alt, LEGACY)),
                     weak=model.summarise([r for r in all_ if not r["legacy_supported"]], alt),
                     by_tree={str(tree): model.summarise([r for r in common if r["tree"] == tree], alt) for tree in order})
    full = out / "all_measured"
    prepare(records, full)
    signed |= fingerprints([plan, *out.rglob("*.npz"), *out.rglob("calibration.json")])
    require_hashes(signed)
    save(out / "verified_selective.json", dict(schema=SCHEMA, measures=summaries, rows=all_, inputs=signed,
         frozen_full_fit=str(full), scope="Does not claim a new physical trial or trained controller. Keep "
         "the legacy matched subset distinct from the broader common cohort."))
    print(json.dumps(dict(common=len(common), legacy=len(same), results={k: {m: d["brier"] for m, d in summaries[k].items()}
          for k in ("common", "legacy_subset", "weak")})), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "prior", "reference", "roster", "output"):
        p.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    a = p.parse_args()
    with sealed_hash_session():
        compare(a.source, a.prior, a.reference, a.roster, a.output)
