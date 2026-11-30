"""Trace a native ranking error back to the signed pre-contact residual."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import orchard_native_rank_disagreement as experiment
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_contact_value import physical_probability


SCHEMA = "native-contact-residual-diagnostic-v110"
LIVE = experiment.LIVE


def signed_bias(train):
    groups = {}
    for t in train:
        x = t["features"]
        groups.setdefault(t["tree"], []).append(t["physical_mm"] - (x["cylinder_mm"] - x["pad_mm"]))
    if len(groups) < 2:
        raise ValueError("Physical calibration needs more than one historical tree")
    return float(np.mean([np.mean(v) for v in groups.values()]))


def discrepancy(source, train, fitted, width, bias):
    observed = np.asarray(source["features"]["x"])
    expected = np.asarray([r["features"]["x"] for r in train])
    _, _, scale = fitted[0]
    if not np.isfinite([*observed.tolist(), bias, width]).all():
        raise ValueError("Nonfinite signed residual")
    geometry = source["features"]["cylinder_mm"] - source["features"]["pad_mm"]
    learned = float(np.mean([LIVE.endpoint.predict([source], f, "contact", calibrated=True)[0]["center_mm"]
                             for f in fitted]))
    outside = [name for name, value, lo, hi in zip(LIVE.endpoint.FEATURES, observed, expected.min(0), expected.max(0), strict=True)
               if not lo - 1e-8 <= value <= hi + 1e-8]
    return dict(geometry_mm=geometry, learned_mm=learned, learned_residual_mm=learned - geometry,
                centered_geometry_mm=geometry + bias, centered_score=physical_probability(geometry + bias, width),
                out_of_training_range=outside,
                nearest_training_distance_scaled=float(np.min(np.linalg.norm((expected - observed) / scale.numpy(), axis=1))))


def audit(task, corpus, out):
    torch.set_num_threads(2)
    native, paired, ver = (task / name for name in ("verified_native.json", "verified.json", "verified_disagreements.json"))
    n, p, q, c = map(read, (native, paired, ver, corpus))
    if q["schema"] != experiment.SCHEMA or n["pending"] or p["pending"]:
        raise ValueError("Require the complete original registered comparison")
    signed = n["inputs"] | p["inputs"] | q["inputs"] | c["inputs"] | fingerprints([native, paired, ver, corpus, Path(__file__)])
    require_hashes(signed)
    measured = {r["id"]: r for r in n["rows"]}
    report = []
    for pair in p["pairs"]:
        physical = {r["action"]: r["contact"] for r in pair["rows"]}
        scores = []
        for r in pair["rows"]:
            obs = measured[r["id"]]
            if not obs.get("decision") or not obs.get("native_ramp"):
                continue
            cfg = read(task / r["id"] / "protocol.json")
            declared = read(Path(cfg["model_config"]))
            train = [row for row in c["rows"] if row["key"] in declared["keys"]]
            if (len(train) != len(declared["keys"]) or obs["tree"] in {s["tree"] for s in train} or
                    any(t.get("features") is None for t in train)):
                raise ValueError("The diagnostic calibration cannot learn from any challenge outcome")
            bias = signed_bias(train)
            fitted, width = LIVE.weights(cfg)
            d = obs["decision"]
            pair_scores = [discrepancy(z, train, fitted["contact"], width, bias) for z in d["candidates"]]
            actual = pair_scores[d["choice"]]
            actual["observed_mm"] = obs["physical"]["relative_error_m"] * 1000.
            actual["observed_residual_mm"] = actual["observed_mm"] - actual["geometry_mm"]
            probabilities = [z["centered_score"] for z in pair_scores]
            pick = int(np.argmax(probabilities)) if abs(probabilities[0] - probabilities[1]) > 1e-6 else None
            scores.append(dict(id=r["id"], executed=d["choice"], train_bias_mm=bias, candidates=pair_scores,
                               centered_geometry_action=pick,
                               observed_choice=physical.get(pick) if pair["both_contacts_observed"] else None))
        report.append(dict(park=pair["park"], matched=pair["matched"], pairs=scores))
    save(out, dict(schema=SCHEMA, inputs=signed, rows=report,
         scope="Post-hoc mechanism check. Fit one signed intercept on historical physical labels only, keeping "
               "the original cylinder width. This extra comparator is not a preregistered rollout or deployment."))
    print(json.dumps({p["park"]: [r["centered_geometry_action"] for r in p["pairs"]] for p in report}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("task", "corpus", "output"):
        p.add_argument("--" + k, type=lambda s: Path(s).resolve(), required=True)
    a = p.parse_args()
    audit(a.task, a.corpus, a.output)
