"""Rank two checked terminal approaches from the original causal wrist images."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import orchard_preclose_contact_live as live
from . import orchard_radius_frozen_rankers as models
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "native-radius-ranker-shadow-parity-v127"
METHODS = models.METHODS


def descriptor(frames, target, base, pad_mm, optics):
    cylinder = live.endpoint.cylinder
    solve = cylinder.solve
    shapes = {}

    def scored(groups, seed):
        for radius in models.earlier.GRID_MM:
            v = models.earlier.options(groups, seed, solve, radius)
            if v is not None:
                shapes[str(radius)] = v
        return solve(groups, seed)

    with patch.object(cylinder, "solve", scored):
        features = live.endpoint.describe(frames, target, base, pad_mm, optics)
    selected = min(shapes.values(), key=lambda q: q["loss"], default=None)
    return features, dict(options=shapes, selected=selected)


def choice(candidates, mode):
    if mode not in METHODS or len(candidates) != 2:
        raise ValueError("Only the registered methods and two alternatives can be compared")
    if not all(r.get("scores") for r in candidates):
        return None
    scores = [r["scores"][mode] for r in candidates]
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite verified terminal contact score")
    return int(np.argmax(scores)) if abs(scores[0] - scores[1]) > 1e-6 else None


def ranker(fitted, calibration):
    def rank(protocol, frames, nominal, base, optics, unused):
        mode = protocol["case"]["selector"]
        rows, profiles = [], []
        for trim in protocol["trim_menu_m"]:
            target = live.reference.shifted_terminal(nominal, trim)
            features, profile = descriptor(frames, target, base, protocol["bias_m"] * 1000., optics)
            rows.append(dict(trim_m=trim, target=target, features=features))
            profiles.append(profile)
        if not all(r["features"] is not None for r in rows):
            return rows, choice(rows, mode)
        predicted = models.learned_scores([r["features"] for r in rows], fitted)
        for r, shape, scores in zip(rows, profiles, predicted, strict=True):
            center = r["features"]["cylinder_mm"] - r["features"]["pad_mm"]
            radius = {}
            for name in (models.earlier.VISUAL, models.UNBIASED):
                use = models.selected_radius(shape, name)
                scores[name] = models.earlier.score_from_radius(use, center, calibration[name])
                radius[name] = use["radius_mm"] if use else None
            r.update(scores=scores, score=scores[mode], estimated_radius_mm=radius)
        return rows, choice(rows, mode)
    return rank


def replay(reference, fitted, output):
    torch.set_num_threads(2)
    ref, weights = reference / "verified_native.json", fitted / "verified_frozen_fit.json"
    runs, model = map(read, (ref, weights))
    if runs["pending"] or model["schema"] != models.SCHEMA:
        raise ValueError("Use all original causal decisions with the sealed weights")
    training = set(read(fitted / "plan.json")["train_trees"])
    rank = ranker(models.load_interval(Path(model["fitted"])), model["calibration"])
    signed = runs["inputs"] | model["inputs"] | fingerprints([ref, weights, Path(__file__)])
    result = []
    for r in runs["rows"]:
        d = r.get("decision")
        if not d:
            continue
        original = reference / r["id"] / "protocol.json"
        cfg = read(original)
        if cfg["case"]["tree"] in training:
            raise ValueError("Do not replay on a native tree that contributed a fit label")
        stationary = Path(cfg["stationary"])
        optics = live.load_fit(Path(read(stationary)["calibration"]))
        files = list(map(Path, d["frames"]))
        frames = [live.rgbd(f) for f in files]
        values, _ = rank(cfg | dict(case=cfg["case"] | dict(selector=METHODS[0])),
                         frames, d["nominal"], d["base"], optics, None)
        if any(a["features"] != b["features"] or a["target"] != b["target"]
               for a, b in zip(values, d["candidates"], strict=True)):
            raise ValueError("The new scorer did not preserve the original two causal descriptors and tool goals")
        signed |= fingerprints([original, stationary, *files])
        result.append(dict(id=r["id"], assigned_tree=cfg["case"]["tree"], choices={m: choice(values, m) for m in METHODS},
                           original_choice=d["choice"], observed_contact=r["contact"], values=values))
    require_hashes(signed)
    save(output, dict(schema=SCHEMA, rows=result, inputs=signed, scope="New checkpoint smoke test on exactly archived "
         "mobile pre-action frames, not a physical close for any unexecuted comparison."))
    print(json.dumps([dict(id=r["id"], choices=r["choices"], original=r["original_choice"]) for r in result]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("reference", "fitted", "output"):
        p.add_argument("--" + k, required=True, type=lambda v: Path(v).resolve())
    a = p.parse_args()
    replay(a.reference, a.fitted, a.output)
