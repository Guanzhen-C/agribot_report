"""Compare nominal, vision-estimated and given-width geometry on held-out trees."""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import orchard_contact_envelope as envelope
from . import orchard_stem_radius_cross as cross
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "radius-shift-whole-tree-holdout-v123"
GRID_MM = tuple(round(1.4 + .1 * i, 2) for i in range(9))
VISUAL, GIVEN = "rgbd_estimated_radius", "declared_radius_control"
SCORES = (*envelope.METHODS, VISUAL, GIVEN)


def options(groups, seed, cylinder, radius_mm):
    result = cylinder(groups, seed, radius_mm / 1000.)
    if not result["valid"]:
        return None
    # Geometric fit error with a small nominal-radius regularizer. No measured radius is an input.
    error = np.mean([r["median_mm"] ** 2 + .15 * (1. - r["in_band"] / r["n"]) for r in result["fit"]])
    return dict(radius_mm=radius_mm, center_mm=result["offset_m"] * 1000.,
                loss=float(error + .02 * ((radius_mm - cross.NOMINAL_MM) / .4) ** 2))


def visual_profile(row, optics):
    training = cross.base.pair.training
    cylinder = envelope.endpoint.cylinder
    read_frame, solve = training.rgbd, cylinder.solve
    first, longer = [read_frame(Path(k["path"])) for k in row["camera"][:2]]
    shorter = read_frame(Path(row["short_view"]["path"]))
    result = []
    for other, name in ((shorter, "short"), (longer, "long")):
        fitted = []

        def profile(groups, seed):
            fitted.extend(o for z in sorted(set(GRID_MM + cross.RADII_MM))
                          if (o := options(groups, seed, solve, z)) is not None)
            return solve(groups, seed)

        with patch.object(cylinder, "solve", profile):
            old = envelope.endpoint.describe((first, other), row["planned"], row["camera"][1]["base"], 0., optics)
        expected = row["features_by_baseline"][name]
        if (not old or not np.allclose(old["x"], expected["x"], atol=1e-6, rtol=0.) or
                abs(old["cylinder_mm"] - expected["cylinder_mm"]) > 1e-6):
            raise ValueError("Radius profile must come from the exact recorded pre-action observations")
        grid = [v for v in fitted if v["radius_mm"] in GRID_MM]
        result.append(dict(selected=min(grid, key=lambda r: r["loss"]) if grid else None,
                           options={str(v["radius_mm"]): v for v in fitted}))
    return result


def geometry_args(v, nominal_center):
    return (v["center_mm"], v["radius_mm"]) if v is not None else (nominal_center, cross.NOMINAL_MM)


def given_option(profile, radius, fallback_center):
    return profile["options"].get(str(radius), dict(center_mm=fallback_center, radius_mm=radius))


def calibrate(rows, features, truth, method):
    records = {}
    for r in rows:
        if r["key"] not in features:
            continue
        group = records.setdefault(r["tree"], [])
        for profile, nominal in zip(features[r["key"]], r["views"], strict=True):
            center = nominal["cylinder_mm"] - nominal["pad_mm"]
            version = profile["selected"] if method == VISUAL else given_option(profile, truth[r["key"]], center)
            c, _ = geometry_args(version, center)
            group.append(r["physical_mm"] - c)
    if len(records) < 2:
        raise ValueError("Vision geometry calibration needs two other trees")
    bias = float(np.mean([np.mean(v) for v in records.values()]))
    sigma = float(np.clip(np.sqrt(np.mean([np.mean((np.asarray(v) - bias) ** 2) for v in records.values()])), .08, 2.))
    return bias, sigma


def score_from_radius(option, center, calibration):
    y, r = geometry_args(option, center)
    bias, sigma = calibration
    allowance = max(0., r - 1000. * cross.CLOSE_M)
    if allowance == 0.:
        return 1e-5
    return float(envelope.geometry(sigma, torch.tensor(y + bias), torch.tensor([-allowance, allowance])))


def scores_by_tree(groups, selector):
    eligible = [[r for r in rows if selector(r)] for rows in groups.values()]
    eligible = [r for r in eligible if r]
    scores = {}
    for key in SCORES:
        stats = []
        for rows in eligible:
            p = np.array([[s[key] for s in r["scores"]] for r in rows])
            y = np.array([[r["contact"]] for r in rows])
            stats.append([np.square(p - y).mean(), np.equal(p >= .5, y).mean()])
        if stats:
            brier, accuracy = map(float, np.mean(stats, axis=0))
            scores[key] = dict(brier=brier, accuracy=accuracy)
    return dict(probes=sum(map(len, eligible)), trees=len(eligible), scores=scores)


def run(old, declared, paired, radius_bank, optics_path, out):
    torch.set_num_threads(2)
    registered = read(radius_bank / "protocol.json")
    nominal = Path(registered["nominal_source"]) / "verified_baselines.json"
    variants = radius_bank / "verified_baselines.json"
    witness = radius_bank / "verified_radius_pairs.json"
    old_data, declaration, previous, base, changed, audit = map(read, (old, declared, paired, nominal, variants, witness))
    if changed["schema"] != cross.SCHEMA or audit["schema"] != cross.SCHEMA:
        raise ValueError("The variation bank must have independent pad and actual shape evidence")
    history, original_pair = envelope.earlier.episodes(old_data, declaration, previous)
    neutral = envelope.paired_rows(base)
    varied = envelope.paired_rows(changed | dict(schema=envelope.dense.SCHEMA))
    proof = {r["key"]: r for r in audit["rows"]}
    radii = {r["key"]: float(proof[r["key"]]["cylinder_radius_mm"]) for r in varied} | {
             r["key"]: cross.NOMINAL_MM for r in neutral}
    matched = {r["nominal"]["key"] for r in proof.values()}
    signed = old_data["inputs"] | previous["inputs"] | base["inputs"] | changed["inputs"] | audit["inputs"] | fingerprints([
        old, declared, paired, nominal, variants, witness, optics_path, Path(__file__), Path(envelope.__file__),
        Path(envelope.endpoint.cylinder.__file__)])
    require_hashes(signed)
    all_new, known = neutral + varied, history + original_pair
    all_ids = [r["key"] for r in all_new + known]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Do not repeat a native closure in the model fitting cohorts")
    runs = list(envelope.folds(known, all_new))
    out.mkdir(exist_ok=False, parents=True)
    plan = out / "plan.json"
    save(plan, dict(schema=SCHEMA, inputs=signed, grid_mm=GRID_MM, models=SCORES, folds=[dict(held=tree,
         training=[r["key"] for r in train], tests=[r["key"] for r in test if r["key"] in proof or r["key"] in matched])
         for tree, train, test in runs], scope="Planted size is only used for the declared-radius upper control, "
         "in interpreting results, and in splitting the count by condition. Learners and radius inference use only early camera data."))
    optics = cross.base.pair.training.load_fit(optics_path)
    profiles = {r["key"]: visual_profile(r, optics) for r in all_new}
    save(out / "pre_action_profiles.json", dict(rows=profiles, inputs=signed))
    groups = {}
    for held, train, reserved in runs:
        training = out / f"exclude_{held}"
        fit = envelope.fit(train, training)
        ref = envelope.earlier.fit(train, training / "center_reference")
        cal = {k: calibrate(train, profiles, radii, k) for k in (VISUAL, GIVEN)}
        save(training / "geometric_calibration.json", cal)
        groups[str(held)] = []
        for r in reserved:
            key = r["key"]
            if key not in proof and key not in matched:
                continue
            p = envelope.predictions(r["views"], fit, ref)
            for v, prior, a in zip(profiles[key], r["views"], p, strict=True):
                center = prior["cylinder_mm"] - prior["pad_mm"]
                a[VISUAL] = score_from_radius(v["selected"], center, cal[VISUAL])
                a[GIVEN] = score_from_radius(given_option(v, radii[key], center), center, cal[GIVEN])
            groups[str(held)].append(dict(key=key, contact=r["contact"], radius_mm=radii[key],
                         actual_mm=r["physical_mm"], scores=p, visual=[v["selected"] for v in profiles[key]],
                         given_available=[str(radii[key]) in v["options"] for v in profiles[key]]))
    stats = dict(all=scores_by_tree(groups, lambda _: True), perturbed=scores_by_tree(groups, lambda r: r["key"] in proof),
                 changed=scores_by_tree(groups, lambda r: r["key"] in proof and not proof[r["key"]]["nominal_agrees"]))
    signed |= fingerprints([plan, out / "pre_action_profiles.json", *out.rglob("*.npz"), *out.rglob("fit.json"),
                            *out.rglob("geometric_calibration.json")])
    require_hashes(signed)
    support = dict(Counter(sum(v is not None for v in r["visual"]) for rs in groups.values() for r in rs))
    save(out / "verified_radius_holdout.json", dict(schema=SCHEMA, inputs=signed, heldout=groups,
         metrics=stats, visual_supported_views_per_episode=support, original_physical_count=len(audit["rows"]),
         scope="Grouped exploratory analysis of parked synthetic perturbations, not natural size transfer or mobile gain. "
               "Unavailable visual radius fits fall back to fixed nominal geometry and are counted; the given-size control "
               "gets the declared radius only, never the actual closing position."))
    print(json.dumps(dict(metrics=stats, support=support)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("old", "declared", "paired", "radius-bank", "optics", "output"):
        p.add_argument("--" + k, required=True, type=lambda s: Path(s).resolve())
    a = p.parse_args()
    run(a.old, a.declared, a.paired, a.radius_bank, a.optics, a.output)
