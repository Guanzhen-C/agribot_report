"""Freeze the contact-interval learner and stronger shape controls before mobile scoring."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from . import orchard_contact_envelope as envelope
from . import orchard_radius_confirmation_sites as sites
from . import orchard_radius_holdout as earlier
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_contact_value import CORRIDOR_MM


SCHEMA = "frozen-radius-rankers-and-unbiased-shape-v125"
MODES = (envelope.PLAIN, envelope.PAIRED)
UNBIASED = "unregularized_rgbd_radius"
METHODS = (envelope.FIXED, earlier.VISUAL, UNBIASED, *MODES)


def selected_radius(profile, method):
    if method == earlier.VISUAL:
        return profile["selected"]
    if method != UNBIASED:
        raise ValueError("Unknown image-only cylinder estimator")
    return min((r for r in profile["options"].values() if r["radius_mm"] in earlier.GRID_MM),
               key=lambda r: r["loss"] - .02 * ((r["radius_mm"] - earlier.cross.NOMINAL_MM) / .4) ** 2,
               default=None)


def load_interval(folder):
    f = read(folder / "fit.json")
    models, shared = {method: [] for method in MODES}, None
    for method in MODES:
        for seed in envelope.endpoint.SEEDS:
            net = envelope.endpoint.Endpoint().net.eval()
            with np.load(folder / f"{method}_{seed}.npz", allow_pickle=False) as weights:
                net.load_state_dict({k: torch.from_numpy(weights[k]) for k in net.state_dict()})
                norm = (torch.from_numpy(weights["mean"]), torch.from_numpy(weights["scale"]))
            if shared is None:
                shared = norm
            elif any(not torch.equal(a, b) for a, b in zip(shared, norm, strict=True)):
                raise ValueError("Equal-data methods must share exact training normalization")
            models[method].append(net)
    bias, sigma, transit = (float(f[k]) for k in ("offset_bias_mm", "offset_sigma_mm", "transition_sigma_mm"))
    bounds = torch.tensor(f["capture_bounds_mm"], dtype=torch.float32)
    if (not all(map(math.isfinite, (bias, sigma, transit))) or sigma <= 0. or transit <= 0. or
            len(bounds) != 2 or not bounds[0] < 0. < bounds[1] or
            not all(torch.isfinite(v).all() for v in shared) or not (shared[1] > 0).all()):
        raise ValueError("The immutable reference must define a finite capture model")
    return models, *shared, bias, sigma, bounds, transit


def learned_scores(views, fitted):
    heads, mean, scale, bias, width, bounds, transition = fitted
    x = torch.tensor([v["x"] for v in views], dtype=torch.float32)
    y = torch.tensor([v["cylinder_mm"] - v["pad_mm"] for v in views], dtype=torch.float32) + bias
    z = ((x - mean) / scale).clamp(-5., 5.)
    with torch.no_grad():
        s = {envelope.FIXED: envelope.geometry(width, y, torch.tensor([-CORRIDOR_MM, CORRIDOR_MM]))}
        for mode, nets in heads.items():
            s[mode] = torch.stack([envelope.geometry(width, y, bounds + envelope.LOCAL_MM * n(z).tanh(), transition)
                                  for n in nets]).mean(0)
    return [{key: float(values[i]) for key, values in s.items()} for i in range(len(views))]


def fit_rows(previous, training):
    source = read(previous / "plan.json")
    paths = [Path(p) for p in source["inputs"] if Path(p).name in
             ("causal_corpus.json", "training.json", "verified_baselines.json")]
    old, = [p for p in paths if p.name == "causal_corpus.json"]
    bank = {}
    for p in paths:
        if p.name == "verified_baselines.json":
            value = read(p)
            bank[value["schema"]] = (p, value)
    # The original V123 plan records exact legacy training IDs; do not switch to another legacy fold.
    declared, = [p for p in paths if p.name == "training.json" and p.parent.name == "exclude_137"]
    orig = bank[envelope.earlier.acquisition.STUDY][1]
    nominal, variants = bank[envelope.dense.SCHEMA][1], bank[earlier.cross.SCHEMA][1]
    history, paired = envelope.earlier.episodes(read(old), read(declared), orig)
    added = envelope.paired_rows(nominal) + envelope.paired_rows(variants | dict(schema=envelope.dense.SCHEMA))
    rows = history + paired + added
    if (len({r["key"] for r in rows}) != len(rows) or {r["tree"] for r in rows} != set(training["training_trees"]) or
            set(r["key"] for r in rows) != {k for fold in source["folds"] for k in fold["training"]}):
        raise ValueError("The final training bank must be exactly the union of the independently audited fitting sets")
    return rows, added


def make(previous, enrollment_path, out):
    torch.set_num_threads(2)
    enrollment = read(enrollment_path)
    study = previous / "verified_radius_holdout.json"
    profile_file = previous / "pre_action_profiles.json"
    evidence, profiles = map(read, (study, profile_file))
    if evidence["schema"] != earlier.SCHEMA or enrollment["schema"] != sites.SCHEMA:
        raise ValueError("Use only the original tree-held-out experiment and pre-enrollment")
    trained, reviews = fit_rows(previous, enrollment)
    evaluated = {r["tree"] for rs in enrollment["options"].values() for r in rs}
    if evaluated & {r["tree"] for r in trained}:
        raise ValueError("Final weights may not use any newly enrolled tree")
    signed = evidence["inputs"] | enrollment["inputs"] | fingerprints([study, profile_file, enrollment_path, Path(__file__)])
    require_hashes(signed)
    out.mkdir(exist_ok=False, parents=True)
    plan = out / "plan.json"
    save(plan, dict(schema=SCHEMA, inputs=signed, methods=METHODS, test_trees=sorted(evaluated),
         train_trees=sorted({r["tree"] for r in trained}), train_ids=[r["key"] for r in trained],
         scope="Same inputs and physical labels as V123. No newly enrolled tree or mobile contact enters fitting. "
               "Predeclare the unregularized radius comparator rather than tuning a shape prior on native results."))
    visual, parity = profiles["rows"], []
    by_id = {r["key"]: r for r in reviews}
    for tree, measured in evidence["heldout"].items():
        fixed = load_interval(previous / f"exclude_{tree}")
        for r in measured:
            probs = learned_scores(by_id[r["key"]]["views"], fixed)
            for reference, fresh in zip(r["scores"], probs, strict=True):
                parity.extend(abs(reference[m] - v) for m, v in fresh.items())
    if len(parity) != 2 * len((envelope.FIXED, *MODES)) * sum(map(len, evidence["heldout"].values())) or max(parity) > 1e-7:
        raise ValueError("Serialized contender cannot reproduce the original image-only decisions")
    fully_fit = out / "all_measured"
    built = envelope.fit(trained, fully_fit)
    restored = load_interval(fully_fit)
    if any(learned_scores(r["views"], built) != learned_scores(r["views"], restored) for r in trained):
        raise ValueError("Restored native weights changed the predictions")
    cal = {method: earlier.calibrate(trained, {k: [v | dict(selected=selected_radius(v, method)) for v in values]
           for k, values in visual.items()}, {}, earlier.VISUAL) for method in (earlier.VISUAL, UNBIASED)}
    comparison = {}
    for tree, history in evidence["heldout"].items():
        train = [r for r in trained if r["tree"] != int(tree)]
        key = UNBIASED
        options = {k: [v | dict(selected=selected_radius(v, key)) for v in values] for k, values in visual.items()}
        bias = earlier.calibrate(train, options, {}, earlier.VISUAL)
        trials = []
        for r in history:
            row = by_id[r["key"]]
            scores = [earlier.score_from_radius(o["selected"], v["cylinder_mm"] - v["pad_mm"], bias)
                      for v, o in zip(row["views"], options[r["key"]], strict=True)]
            trials.append(dict(id=r["key"], predicted_radius=[o["selected"]["radius_mm"] if o["selected"] else None
                    for o in options[r["key"]]], scores=scores, contact=r["contact"], true_radius=r["radius_mm"]))
        comparison[tree] = trials
    brier = float(np.mean([np.mean([(score - row["contact"]) ** 2 for row in trials for score in row["scores"]])
                           for trials in comparison.values()]))
    signed |= fingerprints([plan, *fully_fit.iterdir()])
    require_hashes(signed)
    save(out / "verified_frozen_fit.json", dict(schema=SCHEMA, inputs=signed, fitted=str(fully_fit),
         tested_replay_scores=len(parity), max_score_error=max(parity), calibration=cal, known_tree_brier=brier,
         known_tree_unbiased_radius=comparison, scope="Additional image-only control on the previously exposed V123 "
               "cohort. New mobile sites are frozen but have not supplied a single rank input or closure."))
    print(json.dumps(dict(training=len(trained), test_trees=len(evaluated), parity=len(parity),
                          max_score_error=max(parity), unregularized_brier=brier)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "enrollment", "output"):
        p.add_argument("--" + name, required=True, type=lambda x: Path(x).resolve())
    a = p.parse_args()
    make(a.previous, a.enrollment, a.output)
