"""Learn cost-sensitive value of a checked observation from paired physical closes."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from . import orchard_observation_development_bank as development
from . import orchard_observation_spawn_reissue as reissue
from . import orchard_observation_value as prior
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session


SCHEMA = "paired-risk-priced-observation-v153"
FALSE_CLOSE, MISSED_CLOSE = 4., 1.
CUTOFF = FALSE_CLOSE / (FALSE_CLOSE + MISSED_CLOSE)
POLICIES = ("static_risk", "always_checked", "geometry_risk", "constant_gain", "direct_gain", "factorized_gain")
ROBUST = prior.ROBUST
F = prior.F


def approved(probability):
    return probability is not None and probability >= CUTOFF


def loss(positive, bilateral):
    return FALSE_CLOSE if positive and not bilateral else MISSED_CLOSE if bilateral and not positive else 0.


def conditional_gain(now, chance, true_if_changed):
    """Both decisions share one actual contact label; only a flip can change the loss."""
    benefit_of_closing = (FALSE_CLOSE + MISSED_CLOSE)*true_if_changed-FALSE_CLOSE
    return chance * (-benefit_of_closing if now else benefit_of_closing)


def describe(desc, calibration):
    model = desc["available"][ROBUST]
    p, _, features = prior.state(desc, calibration)
    risk, boundary = MISSED_CLOSE, 0.
    if model is not None:
        items = model["profile"]
        weights = np.exp(-np.array([q["loss"]-items[0]["loss"] for q in items])/prior.GEOMETRY_TEMPERATURE)
        weights /= weights.sum()
        probabilities = [prior.contact.nominal(dict(profile=[q]), calibration) for q in items]
        boundary = float(np.dot(weights, [approved(q) != approved(p) for q in probabilities]))
        risk = min(MISSED_CLOSE*p, FALSE_CLOSE*(1.-p))
    # Only the prefix and the common calibrator are available here. In particular, no
    # realized exposure duration, declared stem width, identity, or close result enters X.
    return p, risk, boundary, [*features, float(approved(p)), risk, boundary]


def data_provenance(record, signed):
    """Verify the consumed physical and optical artifacts, not unrelated historical route logs."""
    paths = set()
    for r in record["rows"]:
        if r["status"] != "usable":
            continue
        p = Path(r["receipt"])
        paths.update((str(p), str(p.parents[1] / "setup.json"), r["link_file"], r["pad_file"]))
        paths.update(q["path"] for q in r["camera"])
        if "short_view" in r:
            paths.add(r["short_view"]["path"])
    evidence = {k: record["inputs"][k] for k in sorted(paths)}
    require_hashes(evidence)
    signed.update(evidence)


def acquire_extension(root, plan, optics, signed):
    """Recover the actual prefix; use the later command only as an independent parity check."""
    bank, pair = development.bank, development.PAIR
    physical = root / "verified_physics.json"
    protocol = root / "protocol.json"
    evidence = read(physical)
    if (evidence["schema"] != pair.bank.SCHEMA or
            evidence["inputs"].get(str(protocol)) != fingerprints([protocol])[str(protocol)]):
        raise ValueError("Expected a finished original physical contact audit")
    signed.update(fingerprints([physical, protocol, root / "seal.json"]))
    step_logs = [root / "attempts" / (j["id"]+".json") for j in plan["jobs"]]
    ledger = {str(p): evidence["inputs"][str(p)] for p in step_logs}
    require_hashes(ledger)
    signed.update(ledger)
    data_provenance(evidence, signed)
    allowed = bank.decoder.station_allowances(plan)
    commands = {}
    for allowance, rows in bank.decoder.rows_by_allowance(evidence, allowed).items():
        with patch.object(pair.training, "CORRIDOR_MM", allowance):
            commands.update((r["key"], r) for r in pair.training.bank_rows(evidence | dict(rows=rows), optics, signed))
    jobs = {j["id"]: j for j in plan["jobs"]}
    expected = {(j["id"], r["index"]) for j in jobs.values() for r in j["probes"]}
    if len(evidence["rows"]) != len(expected) or {(r["station"], r["index"]) for r in evidence["rows"]} != expected:
        raise ValueError("Each registered action needs one outcome row, including unavailable entries")
    for row in evidence["rows"]:
        key = f"{row['station']}:{row['index']:02d}"
        entry = dict(key=key, tree=row["tree"], status=row["status"], contact=None, acquisition=str(root))
        if row["status"] != "usable":
            yield entry
            continue
        receipt = Path(row["receipt"])
        setup = receipt.parents[1] / "setup.json"
        evidence_row, parked = read(receipt), read(setup)
        job = jobs[row["station"]]
        assigned = job["probes"][row["index"]]
        if parked["job"] != job or any(evidence_row[k] != v for k,v in assigned.items()) or row["tree"] != job["tree"]:
            raise ValueError("A different tree, motion or target cannot repair the original observation")
        short_observed = evidence_row["frames"]["early"]["short_middle"]["observation"]
        with patch.object(pair, "SHORT_M", assigned["short_m"]):
            checked, _, _ = pair.check_short(short_observed, evidence_row, row["camera"])
        check, long, terminal = row["camera"]
        command = commands[key]
        if not check["stamp"] < checked["stamp"] < long["stamp"] < command["planned_stamp_ns"] < terminal["stamp"]:
            raise ValueError("The observation must precede physical actuation")
        signed.update(fingerprints([receipt, setup]))
        signed[short_observed["path"]] = short_observed["sha256"]
        require_hashes({short_observed["path"]: short_observed["sha256"]})
        far, short, later = [F.archive.rgbd(Path(q["path"])) for q in (check, checked, long)]
        request = prior.pose_before_short(far, parked["acquisition_center_m"], assigned["lateral_mm"])
        gap = F.endpoint.pose_gap(request, command["planned"])
        entry |= dict(contact=command["contact"], physical_mm=command["physical_mm"], preplan_gap=gap)
        if gap[0] > .00015 or gap[1] > .005:
            yield entry | dict(status="request_inconsistent")
            continue
        yield entry | dict(profiles={name: F.evaluate((far, view), request, short["base"], optics)
                                    for name, view in zip(F.VIEW_NAMES, (short, later), strict=True)},
                           input_frames=[far["path"], short["path"]], later_frame=later["path"],
                           prefix_sim_s=(short["stamp"]-far["stamp"])*1e-9,
                           extra_sim_s=(later["stamp"]-short["stamp"])*1e-9,
                           tail_sim_s=(terminal["stamp"]-later["stamp"])*1e-9)


def fit(rows):
    valid = [r for r in rows if r["status"] == "usable"]
    cal = prior.contact.bias_calibration(valid, ROBUST)
    sample = [describe(r["profiles"]["short"], cal) for r in valid]
    current = np.array([approved(q[0]) for q in sample])
    after = [prior.probability(r["profiles"]["long"], cal) for r in valid]
    changed = np.array([p is not None and approved(p) != accepted for p,accepted in zip(after,current,strict=True)])
    labels = np.array([r["contact"] for r in valid], dtype=bool)
    gains = [loss(a, y)-loss(a ^ h, y) for a,h,y in zip(current,changed,labels,strict=True)]
    trees = [r["tree"] for r in valid]
    direct = prior.fit_net([r[-1] for r in sample], gains, trees)
    x = (torch.tensor([r[-1] for r in sample], dtype=torch.float32)-direct["center"])/direct["scale"]
    x = x.clamp(-4., 4.)
    counts = Counter(trees)
    w = torch.tensor([1./counts[t] for t in trees], dtype=torch.float32)
    w /= w.sum()
    flip, truth = (torch.tensor(t, dtype=torch.float32) for t in (changed, labels))
    p_flip = ((w*flip).sum()+.01)/1.02
    p_true = ((w*flip*truth).sum()+.01)/((w*flip).sum()+.02)
    initial = torch.stack([p_flip, p_true]).logit()
    nets = []
    for seed in prior.SEEDS:
        torch.manual_seed(seed)
        net = nn.Sequential(nn.Linear(x.shape[-1], 8), nn.Tanh(), nn.Linear(8, 2))
        with torch.no_grad():
            net[-1].weight.zero_()
            net[-1].bias.copy_(initial)
        opt = torch.optim.AdamW(net.parameters(), lr=.008, weight_decay=.08)
        for _ in range(prior.STEP_BUDGET):
            opt.zero_grad(set_to_none=True)
            logits = net(x)
            change_cost = nn.functional.binary_cross_entropy_with_logits(logits[:, 0], flip, reduction="none")
            truth_cost = nn.functional.binary_cross_entropy_with_logits(logits[:, 1], truth, reduction="none")
            objective = (w*(change_cost + flip*truth_cost)).sum() + .016*(logits-initial).square().mean()
            objective.backward()
            opt.step()
        nets.append(net.eval())
    return direct | dict(factorized=nets, calibration=cal, training_trees=sorted(counts),
                         extra_upper_s=max(r["extra_sim_s"] for r in valid)+prior.MARGIN_S,
                         tail_upper_s=max(r["tail_sim_s"] for r in valid)+prior.MARGIN_S,
                         gains={str(k): v for k,v in sorted(Counter(gains).items())})


def choose(description, bundle, allowed, time_s):
    p, risk, boundary, features = describe(description, bundle["calibration"])
    with torch.no_grad():
        x = ((torch.tensor(features, dtype=torch.float32)-bundle["center"])/bundle["scale"]).clamp(-4., 4.)
        distribution = torch.stack([net(x).sigmoid() for net in bundle["factorized"]])
        samples = conditional_gain(approved(p), distribution[:, 0], distribution[:, 1])
    scores = dict(static_risk=0., always_checked=None, geometry_risk=risk+boundary,
                  constant_gain=bundle["constant"], direct_gain=prior.gain_estimate(bundle, features),
                  factorized_gain=float(samples.mean()-.5*samples.std(unbiased=False)))
    price = prior.PRICE_PER_SIM_S*time_s
    allowed = bool(allowed and math.isfinite(price) and price >= 0.)
    return p, {k: dict(value=s, request=allowed and (s is None or s > price)) for k,s in scores.items()}


def evaluate(rows, bundle):
    for r in rows:
        fields = {k: v for k,v in r.items() if k != "profiles"}
        if r["status"] != "usable":
            yield fields | dict(policies=None)
            continue
        room = prior.T_SIM_NS*1e-9 - r["prefix_sim_s"] - bundle["tail_upper_s"]
        allowed = prior.eligible(room, prior.T_WALL_NS*1e-9, bundle["extra_upper_s"], 0., True)
        p, policies = choose(r["profiles"]["short"], bundle, allowed, bundle["extra_upper_s"])
        q = prior.probability(r["profiles"]["long"], bundle["calibration"])
        for d in policies.values():
            retained = q if d["request"] and q is not None else p
            seconds = r["extra_sim_s"] if d["request"] else 0.
            d.update(final_probability=retained, positive=approved(retained), extra_sim_s=seconds,
                     cost=loss(approved(retained), r["contact"])+prior.PRICE_PER_SIM_S*seconds)
        yield fields | dict(initial_probability=p, later_probability=q, allowed_by_sim_reserve=allowed, policies=policies)


def summary(rows):
    available = [r for r in rows if r["status"] == "usable"]
    trees = sorted({r["tree"] for r in available})
    result = {}
    for mode in POLICIES:
        score = [r["policies"][mode] for r in available]
        per_tree = {str(t): float(np.mean([d["cost"] for r,d in zip(available,score,strict=True) if r["tree"] == t]))
                    for t in trees}
        result[mode] = dict(requested=sum(d["request"] for d in score),
                            false_close=sum(d["positive"] and not r["contact"] for r,d in zip(available,score,strict=True)),
                            missed_close=sum(not d["positive"] and r["contact"] for r,d in zip(available,score,strict=True)),
                            mean_optional_sim_s=float(np.mean([d["extra_sim_s"] for d in score])) if score else None,
                            macro_cost=float(np.mean(list(per_tree.values()))) if per_tree else None, tree_cost=per_tree)
    return dict(assigned=len(rows), statuses=Counter(r["status"] for r in rows),
                usable_trees=trees, methods=result)


def train(original, extension, height, output):
    old, protocol = original / "verified_training.json", original / "protocol.json"
    known, p = read(old), read(protocol)
    manifest = sorted(Path(f) for f in known["inputs"] if Path(f).name == "verified_baselines.json")
    optics_path = Path(p["input_optics"])
    optics = F.archive.load_fit(optics_path)
    signed = fingerprints([old, protocol, optics_path, Path(__file__), Path(prior.__file__)])
    baseline_hashes = {str(p): known["inputs"][str(p)] for p in manifest}
    require_hashes(baseline_hashes)
    signed.update(baseline_hashes)
    old_data = [read(path) for path in manifest]
    for dataset in old_data:
        data_provenance(dataset, signed)
    rows = list(prior.read_pairs(old_data, optics, signed))
    if {r["key"]: (r["tree"], r["contact"]) for r in rows} != {
            r["key"]: (r["tree"], r["contact"]) for r in known["rows"]}:
        raise ValueError("Previously declared physical example identities and labels changed")
    plan, corrected = development.verify(extension), reissue.verify(height)
    if corrected["original"] != str(extension):
        raise ValueError("The Z-only replay must identify its own unavailable originals")
    extra = list(acquire_extension(extension, plan, optics, signed))
    again = list(acquire_extension(height, corrected, optics, signed))
    earliest = {r["key"]: r for r in extra}
    if not all(earliest[r["key"]]["status"] == "not_measured" for r in again):
        raise ValueError("The later separate acquisition cannot replace a physical outcome")
    # Both attempts remain in the denominator; the repeat has its own immutable row identity.
    rows += extra + [r | dict(key=r["key"]+"@z_only") for r in again]
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError("A physical close must never cross a fitting/validation fold")
    trees = sorted({r["tree"] for r in rows})
    evaluated = []
    for t in trees:
        model = fit([r for r in rows if r["tree"] != t])
        evaluated.extend(evaluate([r for r in rows if r["tree"] == t], model))
    model = fit(rows)
    output.mkdir(parents=True, exist_ok=False)
    card = output / "model.json"
    save(card, {k: v for k,v in model.items() if k not in ("center", "scale", "nets", "factorized")}
         | dict(schema=SCHEMA, threshold=CUTOFF, policies=POLICIES, cost_per_second=prior.PRICE_PER_SIM_S))
    files = [card]
    for seed, direct, factorized in zip(prior.SEEDS, model["nets"], model["factorized"], strict=True):
        file = output / f"head_{seed}.npz"
        np.savez_compressed(file, center=model["center"].numpy(), scale=model["scale"].numpy(),
                            **{f"direct.{k}": v.detach().numpy() for k,v in direct.state_dict().items()},
                            **{f"factorized.{k}": v.detach().numpy() for k,v in factorized.state_dict().items()})
        files.append(file)
    signed |= fingerprints(files)
    require_hashes(signed)
    scenarios = summary(evaluated)
    save(output / "verified_development.json", dict(schema=SCHEMA, inputs=signed, rows=evaluated, statistics=scenarios,
         training_trees=trees, training_gains=model["gains"], threshold=CUTOFF,
         scope="Development-only tree-disjoint folds on fixed-action, physically observed paired exposures. Both sides "
               "predict the same eventual pad outcome. Simulated exposure charges are not closed-loop time savings. "
               "Only early view geometry enters the learned observation choice, never authority to actuate."))
    print(json.dumps(dict(gains=model["gains"], statistics=scenarios)), flush=True)


def load_bundle(path):
    info = read(path / "model.json")
    signed = read(path / "verified_development.json")["inputs"]
    files = [path / "model.json", *(path / f"head_{s}.npz" for s in prior.SEEDS)]
    require_hashes({str(p): signed[str(p)] for p in files})
    if info["schema"] != SCHEMA or info["threshold"] != CUTOFF or info["policies"] != list(POLICIES):
        raise ValueError("Expected the frozen risk model")
    nets, fact, norms = [], [], None
    for file in files[1:]:
        with np.load(file, allow_pickle=False) as a:
            pair = tuple(torch.from_numpy(a[k]) for k in ("center", "scale"))
            if norms is not None and any(not torch.equal(x,y) for x,y in zip(norms,pair,strict=True)):
                raise ValueError("The frozen heads must share feature scaling")
            norms = pair
            for group, dest, out in (("direct", nets, len(prior.DECLARED_GAIN)), ("factorized", fact, 2)):
                net = nn.Sequential(nn.Linear(len(norms[0]), 8), nn.Tanh(), nn.Linear(8, out))
                net.load_state_dict({k: torch.from_numpy(a[f"{group}.{k}"]) for k in net.state_dict()})
                dest.append(net.eval())
    return info | dict(center=norms[0], scale=norms[1], nets=nets, factorized=fact)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("original", "extension", "height", "output"):
        p.add_argument("--"+k, required=True, type=lambda s: Path(s).resolve())
    a = p.parse_args()
    torch.set_num_threads(2)
    with sealed_hash_session():
        train(a.original, a.extension, a.height, a.output)
