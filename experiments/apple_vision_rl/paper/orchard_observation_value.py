"""Learn the value of one checked forward observation, not the authority to close."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn

from . import orchard_fragment_contact_learning as contact
from . import orchard_forward_observation_headroom as holdout
from .approach_capture import fingerprints, require_hashes
from .chain_sweep import PREGRASP_DISTANCE
from .joint_stations import read, save
from .orchard_anchor_route_bank import T_SIM_NS, T_WALL_NS
from .sealed_hash_session import sealed_hash_session


SCHEMA = "deadline-conditioned-contact-observation-value-v141"
F = contact.fragment
ROBUST = F.TRIMMED
DECLARED_GAIN = (-4., -1., 0., 1., 4.)
SEEDS = (137, 811, 1607)
STEP_BUDGET = 160
PRICE_PER_SIM_S = .08
MARGIN_S = .20
GEOMETRY_TEMPERATURE = .003
METHODS = ("short_only", "always_long", "geometry_uncertainty", "global_value", "learned_value")
MODES = ("train", "replay", "train-and-replay")


def pose_before_short(first, center_m, offset_mm):
    q = first["tcp"][3:]
    delta = Rotation.from_quat(q).apply([0., center_m + offset_mm*.001, PREGRASP_DISTANCE])
    return [*(np.array(first["tcp"][:3]) + delta).tolist(), *q]


def read_pairs(banks, optics, signed):
    for data in banks:
        for raw in data["rows"]:
            key = f"{raw['station']}:{raw['index']:02d}"
            result = dict(key=key, tree=raw["tree"], status=raw["status"], contact=raw.get("contact"))
            if raw["status"] != "usable":
                yield result
                continue
            proof = Path(raw["receipt"])
            setup_path = proof.parents[1] / "setup.json"
            setup, plan = map(read, (setup_path, proof))
            i = raw["index"]
            if (setup["job"]["tree"] != raw["tree"] or setup["job"]["id"] != raw["station"] or
                    setup["job"]["probes"][i] != {k: plan[k] for k in ("index", "lateral_mm")}):
                raise ValueError("The commanded option must have been declared before the short observation")
            far, later = (F.archive.rgbd(Path(k["path"])) for k in raw["camera"][:2])
            short = F.archive.rgbd(Path(raw["short_view"]["path"]))
            terminal_ns = raw["camera"][2]["stamp"]
            if not far["stamp"] < short["stamp"] < later["stamp"] < raw["planned_stamp_ns"] < terminal_ns:
                raise ValueError("Non-causal sequence of acquisition or execution stamps")
            requested = pose_before_short(far, setup["acquisition_center_m"], plan["lateral_mm"])
            gap = F.endpoint.pose_gap(requested, raw["planned"])
            if gap[0] > .00015 or gap[1] > .005:
                # Keep the assignment, but do not let the later execution pose repair an input.
                yield result | dict(status="request_inconsistent", preplan_gap=gap)
                continue
            base = short["base"]
            features = {name: F.evaluate((far, view), requested, base, optics)
                        for name, view in zip(F.VIEW_NAMES, (short, later), strict=True)}
            signed.update(fingerprints([setup_path, proof]))
            yield result | dict(physical_mm=raw["physical_mm"], profiles=features, preplan_gap=gap,
                                input_frames=[far["path"], short["path"]], later_frame=later["path"],
                                prefix_sim_s=(short["stamp"]-far["stamp"])*1e-9,
                                extra_sim_s=(later["stamp"]-short["stamp"])*1e-9,
                                tail_sim_s=(terminal_ns-later["stamp"])*1e-9)


def probability(desc, cal):
    model = desc["available"][ROBUST]
    return contact.nominal(model, cal) if model is not None else None


def state(desc, cal):
    """No long-view descriptor, true width, identity or physical outcome is an input."""
    model = desc["available"][ROBUST]
    axes = [float(x) for x in desc.get("original_axes", (False, False))]
    slabs = [float(x) for x in desc.get("slabs", (0, 0))]
    if model is None:
        return None, 1., [*axes, *slabs, 0., .5, 0., 0., 1., 0., 0., 0.]
    profile = model["profile"]
    probs = np.array([contact.nominal(dict(profile=[p]), cal) for p in profile])
    losses = np.array([p["loss"] - profile[0]["loss"] for p in profile])
    weights = np.exp(-losses / GEOMETRY_TEMPERATURE)
    weights /= weights.sum()
    p = float(probs[0])
    crossing = float(np.dot(weights, (probs >= .5) != (p >= .5)))
    geometry_risk = (4.*(1.-p) if p >= .5 else p) + crossing
    g = model["geometry"]
    margin = g["radius_mm"] - contact.PAD_MM - abs(g["center_mm"] + cal["bias_mm"])
    return p, geometry_risk, [*axes, *slabs, 1., p, margin, g["radius_mm"], crossing,
                              float(np.sqrt(np.dot(weights, (probs-p)**2))),
                              float(g["normal_support"]), float(np.ptp([r["radius_mm"] for r in profile]))]


def loss(score, actual):
    if score is None or score < .5:
        return int(actual)
    return 4 * (not actual)


def eligible(sim_room_s, wall_room_s, optional_sim_s, optional_wall_s, route_checked):
    return (route_checked and all(math.isfinite(x) and x >= 0.
                                  for x in (sim_room_s, wall_room_s, optional_sim_s, optional_wall_s))
            and sim_room_s >= optional_sim_s and wall_room_s >= optional_wall_s)


def fit_net(features, change, trees):
    x = torch.tensor(features, dtype=torch.float32)
    freq = Counter(trees)
    w = torch.tensor([1./freq[t] for t in trees], dtype=torch.float32)
    w /= w.sum()
    center = (x*w[:, None]).sum(0)
    scale = (((x-center).square()*w[:, None]).sum(0).sqrt()).clamp(min=.10)
    z = ((x-center)/scale).clamp(-4., 4.)
    class_ = torch.tensor([DECLARED_GAIN.index(g) for g in change], dtype=torch.long)
    prior = (torch.zeros(len(DECLARED_GAIN)).scatter_add_(0, class_, w) + .01).log()
    nets = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x.shape[-1], 8), nn.Tanh(), nn.Linear(8, len(DECLARED_GAIN)))
        with torch.no_grad():
            net[-1].weight.zero_()
            net[-1].bias.copy_(prior)
        opt = torch.optim.AdamW(net.parameters(), lr=.008, weight_decay=.08)
        for _ in range(STEP_BUDGET):
            opt.zero_grad(set_to_none=True)
            err = nn.functional.cross_entropy(net(z), class_, reduction="none")
            objective = (w*err).sum() + .016 * (net(z) - prior).square().mean()
            objective.backward()
            opt.step()
        nets.append(net.eval())
    constant = float(np.dot(w.numpy(), change))
    return dict(center=center, scale=scale, nets=nets, constant=constant)


def fitted(train):
    valid = [r for r in train if r["status"] == "usable"]
    cal = contact.bias_calibration(valid, ROBUST)
    rows, targets = [], []
    for r in valid:
        score, _, features = state(r["profiles"]["short"], cal)
        second = probability(r["profiles"]["long"], cal)
        y = r["contact"]
        rows.append(features)
        targets.append(loss(score, y) - loss(second if second is not None else score, y))
    result = fit_net(rows, targets, [r["tree"] for r in valid])
    return result | dict(calibration=cal, extra_upper_s=max(r["extra_sim_s"] for r in valid)+MARGIN_S,
                         tail_upper_s=max(r["tail_sim_s"] for r in valid)+MARGIN_S,
                         gain_labels={str(k): v for k, v in sorted(Counter(targets).items())})


def gain_estimate(bundle, features):
    with torch.no_grad():
        x = ((torch.tensor(features, dtype=torch.float32)-bundle["center"])/bundle["scale"]).clamp(-4., 4.)
        gain = torch.tensor(DECLARED_GAIN, dtype=torch.float32)
        ensemble = torch.stack([(net(x).softmax(-1)*gain).sum() for net in bundle["nets"]])
    return float(ensemble.mean() - .5*ensemble.std(unbiased=False))


def select(method, desc, bundle, allowed, optional_s):
    if method not in METHODS:
        raise ValueError("Observation decisions must use one of the frozen policies")
    p, risk, features = state(desc, bundle["calibration"])
    predicted_gain = dict(short_only=0., always_long=math.inf, geometry_uncertainty=risk,
                          global_value=bundle["constant"])
    proposed = gain_estimate(bundle, features) if method == "learned_value" else predicted_gain[method]
    request = bool(allowed and (proposed > PRICE_PER_SIM_S*optional_s or (p is None and method != "short_only")))
    return dict(request=request, score=p, estimated_gain=proposed if math.isfinite(proposed) else None)


def apply(rows, bundle):
    for r in rows:
        out = {k: r[k] for k in ("key", "tree", "status", "contact")}
        if r["status"] != "usable":
            yield out | dict(conditions=None, policies={k: None for k in METHODS})
            continue
        room = T_SIM_NS*1e-9 - r["prefix_sim_s"] - bundle["tail_upper_s"]
        # Historical pairs contain the checked motion; no wall clock gate can be reconstructed here.
        allowed = eligible(room, T_WALL_NS*1e-9, bundle["extra_upper_s"], 0., True)
        short, other = (r["profiles"][k] for k in F.VIEW_NAMES)
        second = probability(other, bundle["calibration"])
        policy = {}
        for mode in METHODS:
            d = select(mode, short, bundle, allowed, bundle["extra_upper_s"])
            score = second if d["request"] and second is not None else d["score"]
            t = r["extra_sim_s"] if d["request"] else 0.
            y = r["contact"]
            policy[mode] = d | dict(final_probability=score, cost=loss(score, y)+PRICE_PER_SIM_S*t, extra_sim_s=t,
                                   positive=score is not None and score >= .5)
        yield out | dict(conditions=dict(allowed_by_sim_reserve=allowed, sim_slack_before_option_s=room,
                                          short_probability=policy["short_only"]["score"], long_probability=second),
                         policies=policy)


def summary(rows):
    available = [r for r in rows if r["status"] == "usable"]
    stats = {}
    for method in METHODS:
        records = [r["policies"][method] for r in available]
        by_tree = defaultdict(list)
        for r, p in zip(available, records, strict=True):
            by_tree[r["tree"]].append(p["cost"])
        stats[method] = dict(requests=sum(p["request"] for p in records), decided=sum(p["final_probability"] is not None for p in records),
            false_positive=sum(p["positive"] and not r["contact"] for r, p in zip(available, records, strict=True)),
            false_negative=sum(not p["positive"] and r["contact"] for r, p in zip(available, records, strict=True)),
            mean_extra_sim_s=mean(p["extra_sim_s"] for p in records) if records else None,
            macro_cost=mean(mean(v) for v in by_tree.values()) if by_tree else None)
    return dict(assigned=len(rows), admitted=len(available), evidence_status=Counter(r["status"] for r in rows), methods=stats)


def write_bundle(path, result):
    save(path / "model.json", {k: v for k, v in result.items() if k not in ("nets", "center", "scale")}
         | dict(schema=SCHEMA, seeds=SEEDS, price=PRICE_PER_SIM_S))
    for seed, net in zip(SEEDS, result["nets"], strict=True):
        np.savez_compressed(path / f"head_{seed}.npz", mean=result["center"].numpy(), scale=result["scale"].numpy(),
                            **{k: v.detach().numpy() for k, v in net.state_dict().items()})


def load_bundle(path):
    info = read(path / "model.json")
    if info["schema"] != SCHEMA or info["seeds"] != list(SEEDS) or info["price"] != PRICE_PER_SIM_S:
        raise ValueError("Incorrect frozen observation policy manifest")
    fitted, norms = [], None
    for seed in SEEDS:
        with np.load(path / f"head_{seed}.npz", allow_pickle=False) as table:
            center, scale = (torch.from_numpy(table[k]) for k in ("mean", "scale"))
            if norms is not None and any(not torch.equal(a, b) for a, b in zip(norms, (center, scale), strict=True)):
                raise ValueError("Ensemble heads use different feature scaling")
            norms = center, scale
            net = nn.Sequential(nn.Linear(len(center), 8), nn.Tanh(), nn.Linear(8, len(DECLARED_GAIN)))
            net.load_state_dict({k: torch.from_numpy(table[k]) for k in net.state_dict()})
            fitted.append(net.eval())
    return info | dict(center=norms[0], scale=norms[1], nets=fitted)


def extract(paths, basis, optics, signed):
    if any(str(path) not in basis["inputs"] for path in paths):
        raise ValueError("Use the original certified observation bank, not resampled pixels")
    require_hashes({str(p): basis["inputs"][str(p)] for p in paths})
    banks = [read(p) for p in paths]
    for p, bank in zip(paths, banks, strict=True):
        signed |= bank["inputs"] | {str(p): basis["inputs"][str(p)]}
    require_hashes(signed)
    return list(read_pairs(banks, optics, signed))


def train(paths, audited, optics_path, out):
    data = read(audited)
    if data["schema"] != F.SCHEMA:
        raise ValueError("Use only the previously verified development closures")
    signed = fingerprints([audited, optics_path, Path(__file__), Path(F.__file__), Path(contact.__file__)])
    rows = extract(paths, data, F.archive.load_fit(optics_path), signed)
    original = {r["key"]: (r["tree"], r["contact"]) for r in data["rows"]}
    observed = {r["key"]: (r["tree"], r["contact"]) for r in rows}
    if len(observed) != len(rows) or observed != original:
        raise ValueError("Do not train with any holdout, duplicate or altered label")
    trees = sorted({r["tree"] for r in rows})
    out.mkdir(parents=True, exist_ok=False)
    save(out / "protocol.json", dict(schema=SCHEMA, inputs=signed, training_trees=trees, seeds=SEEDS, cost_per_second=PRICE_PER_SIM_S,
                                   gains=DECLARED_GAIN, time_margin_s=MARGIN_S, budget_ns=[T_SIM_NS, T_WALL_NS],
                                   source_rows=sorted(original), methods=METHODS, input_optics=str(optics_path)))
    cross_val = []
    for t in trees:
        prepared = fitted([r for r in rows if r["tree"] != t])
        cross_val.extend(apply([r for r in rows if r["tree"] == t], prepared))
    full = fitted(rows)
    write_bundle(out, full)
    signed |= fingerprints([out / "protocol.json", out / "model.json", *(out / f"head_{s}.npz" for s in SEEDS)])
    require_hashes(signed)
    result = summary(cross_val)
    save(out / "verified_training.json", dict(schema=SCHEMA, inputs=signed, training_trees=trees, rows=cross_val,
         prototype="Fixed-horizon offline one-observation value estimate. Only the advice to acquire another frame is learned.",
         fit=dict(gains=full["gain_labels"], extra_upper_s=full["extra_upper_s"], tail_upper_s=full["tail_upper_s"]),
         scope="Whole-tree development folds. Both geometry calibration and the gain head are fitted without the folded tree.",
         statistics=result))
    print(json.dumps(dict(development=result, gain_labels=full["gain_labels"])), flush=True)


def replay(checkpoint, recordings, out):
    ref = checkpoint / "verified_training.json"
    history, baseline = (recordings / n for n in ("verified_scores.json", "verified_baselines.json"))
    head, test = map(read, (ref, history))
    if head["schema"] != SCHEMA or test["schema"] != holdout.scored.SCHEMA:
        raise ValueError("Use the known archival holdout, never a newly tuned release")
    inputs = head["inputs"] | fingerprints([ref, history])
    require_hashes(inputs)
    config = read(checkpoint / "protocol.json")
    rows = extract([baseline], test, F.archive.load_fit(Path(config["input_optics"])), inputs)
    if {r["tree"] for r in rows} & set(head["training_trees"]):
        raise ValueError("The archived test trees may not contribute to this model")
    if len(rows) != test["assigned"]:
        raise ValueError("The contact labels cannot be used to discard original outcomes")
    result = list(apply(rows, load_bundle(checkpoint)))
    stats = summary(result)
    require_hashes(inputs)
    save(out, dict(schema=SCHEMA, inputs=inputs, training_trees=head["training_trees"], rows=result, statistics=stats,
         scope="Exploratory stationary replay on the previously exposed V137 trees, not a blinded result. "
               "One physically witnessed closure supplies a label to both archived view pairs. Clock charges are sim-time exposure intervals, "
               "not measured task latency. Predictions do not authorize a native close."))
    print(json.dumps(dict(archived_holdout=stats)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=MODES)
    for k in ("root", "audit", "optics", "recordings", "report"):
        p.add_argument("--" + k, type=lambda s: Path(s).resolve(), required=k == "root")
    p.add_argument("--bank", action="append", type=lambda v: Path(v).resolve())
    a = p.parse_args()
    torch.set_num_threads(2)
    with sealed_hash_session():
        if a.mode != "replay":
            train(a.bank, a.audit, a.optics, a.root)
        if a.mode != "train":
            replay(a.root, a.recordings, a.report)
