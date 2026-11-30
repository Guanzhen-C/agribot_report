"""Score pre-registered physical holdouts with no retraining or outcome thresholds."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import torch

from . import orchard_fragment_contact_learning as model
from . import orchard_fragment_native_transfer as envelope
from . import orchard_radius_confirmation_bank as confirmation
from . import orchard_selective_contact_calibration as selective
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session


SCHEMA = "frozen-four-tree-physical-contact-confirmation-v138"
geometry = confirmation.geometry
METHODS = (*model.METHODS, *selective.LEARNED, geometry.UNBIASED)


def membership(cfg):
    result = [(j["id"], a["index"], j["tree"], j["radius_mm"], a["lateral_mm"]) for j in cfg["jobs"] for a in j["probes"]]
    if len({(s, i) for s, i, *_ in result}) != len(result):
        raise ValueError("One prespecified physical attempt can appear only once")
    return result


def unregularized(record, optics, calibration):
    old = record["features_by_baseline"]
    if not all(old[k] for k in model.fragment.VIEW_NAMES):
        return None
    fits = geometry.earlier.visual_profile(record, optics)
    return [geometry.earlier.score_from_radius(geometry.selected_radius(d, geometry.UNBIASED),
                old[k]["cylinder_mm"] - old[k]["pad_mm"], calibration)
            for k, d in zip(model.fragment.VIEW_NAMES, fits, strict=True)]


def score_attempts(raw, width, locked, mentor, active, legacy, optics):
    for record in raw:
        key = (record["station"], record["index"])
        row = {k: record[k] for k in ("tree", "station", "index", "status")}
        row["scores"] = {k: None for k in METHODS}
        tree, radius, offset = locked[key]
        row |= dict(radius_mm=radius, command_offset_mm=offset)
        if record["tree"] != tree:
            raise ValueError("Do not transfer a sensor reading across trees")
        if record["status"] == "usable":
            truth = width[(record["station"], record["index"])]
            if (not math.isclose(truth["cylinder_radius_mm"], radius, abs_tol=1e-8) or
                    truth["commanded_mm"] != offset or truth["bilateral"] is not record["contact"]):
                raise ValueError("A result must match its actual planned width, offset and pad trace")
            first, middle = [model.fragment.archive.rgbd(Path(f["path"])) for f in record["camera"][:2]]
            short = model.fragment.archive.rgbd(Path(record["short_view"]["path"]))
            profiles = {k: model.fragment.evaluate((first, frame), record["planned"], record["camera"][1]["base"], optics)
                        for k, frame in zip(model.fragment.VIEW_NAMES, (short, middle), strict=True)}
            descriptor = dict(profiles=profiles)
            cal, heat, heads = mentor
            earlier = model.score(descriptor, cal, heat, heads)
            newer, values = selective.score(model.views(descriptor, model.fragment.ANCHORED), active)
            newer[geometry.UNBIASED] = unregularized(record, optics, legacy)
            row |= dict(scores=earlier | newer, contact=record["contact"], physical_mm=record["physical_mm"], gate=values,
                        early_axes={k: r.get("original_axes") for k, r in profiles.items()})
        yield row


def primary_endpoint(actual, trees):
    treatment, control = (confirmation.PRIMARY[k] for k in ("treatment", "control"))
    keys = (treatment, control)
    scored = [r for r in actual if all(r["scores"][k] is not None for k in keys)]
    performance = model.summarise(scored, keys)
    by_tree = {str(t): model.summarise([r for r in scored if r["tree"] == t], keys) for t in trees}
    delta = {t: d[treatment]["brier"] - d[control]["brier"] if d[treatment]["scored"] else None for t, d in by_tree.items()}
    return dict(scored=len(scored), by_label=Counter(r["contact"] for r in scored), measures=performance,
                delta_by_tree=delta, by_tree=by_tree, all_trees_scored=all(x is not None for x in delta.values()),
                delta_brier=performance[treatment]["brier"] - performance[control]["brier"] if scored else None)


def evaluate(root, out):
    torch.set_num_threads(2)
    lock_path, evidence, mechanical = (root / n for n in ("protocol.json", "verified_baselines.json", "verified_edge_witnesses.json"))
    lock, observed, shape = map(read, (lock_path, evidence, mechanical))
    if (any(a != confirmation.SCHEMA for a in (lock["study"], observed["schema"], shape["schema"])) or
            lock["primary"] != confirmation.PRIMARY):
        raise ValueError("Both the pose and pad verifications must be for the original holdout")
    chosen = membership(lock)
    assigned = {(s, i): (tree, r, o) for s, i, tree, r, o in chosen}
    if set(assigned) != {(r["station"], r["index"]) for r in observed["rows"]} or len(chosen) != len(observed["rows"]):
        raise ValueError("Retain unactuated and non-scored attempts in the original denominator")
    prediction = {k: Path(v) for k, v in lock["prediction_inputs"].items()}
    calibrated, mentor_file, reference, optic = (prediction[k] for k in ("selective", "mentor", "geometry", "optics"))
    fit, old, legacy = map(read, (calibrated, mentor_file, reference))
    full_path = Path(fit["frozen_full_fit"])
    if (fit["schema"], old["schema"], legacy["schema"]) != (selective.SCHEMA, envelope.SCHEMA, geometry.SCHEMA):
        raise ValueError("Use the original stationary-trained networks, not validation-refitted weights")
    trained = set(read(full_path / "calibration.json")["trees"])
    if trained & {r["tree"] for r in observed["rows"]} or trained != set(old["training_trees"]):
        raise ValueError("Constant, selective, and previous networks need the same disjoint development trees")
    require_hashes(lock["inputs"])
    signed = (lock["inputs"] | lock["audit_inputs"] | observed["inputs"] | shape["inputs"] |
              fingerprints([lock_path, evidence, mechanical]))
    require_hashes(signed)
    checked = {(r["park"], r["probe"]): r for r in shape["rows"]}
    if len(checked) != len(shape["rows"]) or set(checked) != {(r["station"], r["index"]) for r in observed["rows"]
                                                            if r["status"] == "usable"}:
        raise ValueError("Every scored close needs exactly one physical shape and contact witness")
    old_heads = old["calibration"], old["temperature"], envelope.load_fit(Path(old["fit"]))
    traces = list(score_attempts(observed["rows"], checked, assigned, old_heads, selective.read_fitted(full_path),
                                 legacy["calibration"][geometry.UNBIASED], model.fragment.archive.load_fit(optic)))
    actual = [r for r in traces if r["status"] == "usable"]
    same = [r for r in actual if all(v is not None for v in r["scores"].values())]
    stats = dict(physical=model.summarise(actual, METHODS), common=model.summarise(same, METHODS),
                 per_tree={str(t): model.summarise([r for r in same if t == r["tree"]], METHODS) for t in lock["groups"]["test"]})
    primary = primary_endpoint(actual, lock["groups"]["test"])
    require_hashes(signed)
    save(out, dict(schema=SCHEMA, inputs=signed, rows=traces, assigned=len(chosen), actuated=len(actual), scoped=len(same),
         measurement_status=Counter(r["status"] for r in traces), primary=primary, measures=stats,
         scope="Prespecified holdout. Reveal target shape and pad truth only for evaluation. No deployed "
         "policy or field success rate is inferred from this stationary physical test."))
    print(json.dumps(dict(assigned=len(chosen), actuated=len(actual), common=len(same), primary=primary,
          methods={k: m["brier"] for k, m in stats["common"].items()})), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "output"):
        p.add_argument("--" + k, required=True, type=lambda v: Path(v).resolve())
    a = p.parse_args()
    with sealed_hash_session():
        evaluate(a.root, a.output)
