"""Apply a stationary-trained fragment model to genuinely executed mobile endpoints."""

import argparse
import json
from pathlib import Path

import torch

from . import orchard_fragment_contact_learning as model
from . import orchard_native_radius_contrast as native
from . import sealed_hash_session as checked_hashes
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "fragment-to-native-contact-transfer-v135"


def freeze(source, roster, out):
    torch.set_num_threads(2)
    raw, target = read(source), read(roster)
    if raw["schema"] != model.fragment.SCHEMA or target["stage"] != native.SCHEMA:
        raise ValueError("Use the audited source lab trials and separately registered mobile assignment")
    trained = {r["tree"] for r in raw["rows"]}
    holdout = {r["tree"] for r in target["cases"]}
    if trained & holdout:
        raise ValueError("The mobile evaluation tree is never an input to fitting")
    # Do not read mobile data files, scores, camera geometry or closure labels while training.
    signed = raw["inputs"] | fingerprints([source, Path(__file__), Path(model.__file__), Path(checked_hashes.__file__)])
    require_hashes(signed)
    out.mkdir(exist_ok=False, parents=True)
    plan = out / "plan.json"
    save(plan, dict(schema=SCHEMA, inputs=signed, raw_training=str(source), training_trees=sorted(trained),
         roster=str(roster), roster_sha256=fingerprints([roster])[str(roster)], tested_trees=sorted(holdout),
         scope="This new calibration is developmental. No mobile training windows, given radius, poses after "
               "the rank or mobile outcomes enter fitted weights. It is never a live controller."))
    calibration = {m: model.bias_calibration(raw["rows"], m) for m in model.fragment.METHODS}
    heat = model.temperature(raw["rows"], calibration[model.fragment.ANCHORED])
    fitted = out / "fit"
    model.train_modes(raw["rows"], calibration[model.fragment.ANCHORED], fitted)
    signed |= fingerprints([plan, *fitted.iterdir()])
    require_hashes(signed)
    save(out / "frozen_fit.json", dict(schema=SCHEMA, inputs=signed, fit=str(fitted), temperature=heat,
         calibration=calibration, train_ids=[r["key"] for r in raw["rows"]], training_trees=sorted(trained)))
    print(json.dumps(dict(probes=len(raw["rows"]), trained_trees=sorted(trained), held=sorted(holdout), profile_temperature=heat)), flush=True)


def load_fit(root):
    import numpy as np
    from torch import nn

    fitted = {k: [] for k in (model.SINGLE, model.PAIRED)}
    norms = None
    for name in fitted:
        for seed in model.risk.endpoint.SEEDS:
            with np.load(root / f"{name}_{seed}.npz", allow_pickle=False) as w:
                stats = torch.from_numpy(w["mean"]), torch.from_numpy(w["scale"])
                n = nn.Sequential(nn.Linear(len(stats[0]), 8), nn.Tanh(), nn.Linear(8, 3))
                n.load_state_dict({k: torch.from_numpy(w[k]) for k in n.state_dict()})
            if norms is None:
                norms = stats
            elif any(not torch.equal(p, q) for p, q in zip(norms, stats, strict=True)):
                raise ValueError("The saved same-data normalization differs across model heads")
            fitted[name].append(n.eval())
    return fitted, *norms


def evaluate(models, outcome, out):
    torch.set_num_threads(2)
    path, plan = models / "frozen_fit.json", models / "plan.json"
    label_file = outcome / "verified_native.json"
    witness = outcome / "verified_contact_contrast.json"
    settings, declaration, raw, audited = map(read, (path, plan, label_file, witness))
    roster = Path(declaration["roster"])
    lock = read(roster)
    require_hashes({str(roster): declaration["roster_sha256"]})
    if (settings["schema"] != SCHEMA or audited["schema"] != native.SCHEMA or raw["pending"] or
            [r["id"] for r in raw["rows"]] != [r["id"] for r in lock["cases"]] or
            {r["tree"] for r in raw["rows"]} & set(settings["training_trees"])):
        raise ValueError("Use all precommitted mobile assignments, with no fit/evaluation tree overlap")
    signed = settings["inputs"] | audited["inputs"] | raw["inputs"] | fingerprints([path, label_file, witness, Path(__file__)])
    require_hashes(signed)
    heads = load_fit(Path(settings["fit"]))
    results = []
    for r in raw["rows"]:
        row = dict(id=r["id"], tree=r["tree"], contact=r["contact"], moved=r["native_ramp"],
                   action=r["assigned_action"], scores={m: None for m in model.METHODS})
        if r.get("decision"):
            d = r["decision"]
            p = read(outcome / r["id"] / "protocol.json")
            optic = Path(read(Path(p["stationary"]))["calibration"])
            frames = [native.trial.LIVE.rgbd(Path(f)) for f in d["frames"]]
            if max(f["stamp"] for f in frames) >= d["decision_stamp_ns"]:
                raise ValueError("Only the two pre-action images may be scored")
            candidate = d["candidates"][r["assigned_action"]]
            if candidate["trim_m"] != r["assigned_trim_m"]:
                raise ValueError("Do not score a candidate other than the registered command")
            observation = model.fragment.evaluate(frames, candidate["target"], d["base"], model.fragment.archive.load_fit(optic))
            adapter = {name: observation for name in model.fragment.VIEW_NAMES}
            # The head works by view; use one old-compatible batch and retain only one score from it.
            scored = model.score(dict(profiles=adapter), settings["calibration"], settings["temperature"], heads)
            row["scores"] = {k: a[0] if a else None for k, a in scored.items()}
            row["prior_scores"] = candidate.get("scores", {})
            row["profile_support"] = observation.get("original_axes")
            signed |= fingerprints([optic, *map(Path, d["frames"])])
        results.append(row)
    paired = [r for r in results if r["moved"] and r["contact"] is not None and all(v is not None for v in r["scores"].values())]
    brier = {k: sum((r["scores"][k]-r["contact"])**2 for r in paired)/len(paired) for k in model.METHODS} if paired else {}
    require_hashes(signed)
    save(out, dict(schema=SCHEMA, rows=results, inputs=signed, scored_common=len(paired), brier=brier,
         scope="One independent tree with executed physical actions. Calibrators were developed after inspecting "
               "stationary support loss. This result does not confirm a general learned policy advantage."))
    print(json.dumps(dict(common=len(paired), outcomes=[{k: r[k] for k in ("id", "contact", "scores")} for r in results], brier=brier)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "evaluate"))
    for k in ("source", "roster", "model", "outcome", "output"):
        p.add_argument("--" + k, required=k == "output", type=lambda v: Path(v).resolve())
    a = p.parse_args()
    with checked_hashes.sealed_hash_session():
        if a.mode == "freeze":
            freeze(a.source, a.roster, a.output)
        else:
            evaluate(a.model, a.outcome, a.output)
