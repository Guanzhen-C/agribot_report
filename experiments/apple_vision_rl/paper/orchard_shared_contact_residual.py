"""Fit a shared pre-contact residual and compare it without runtime authority."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import orchard_native_rank_disagreement as trial
from . import orchard_preclose_contact_study as study
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "shared-lateral-contact-residual-v109"
LIVE = trial.LIVE
METHOD = "shared_contact"
GEOMETRY = "shared_cylinder"


def context(frames, nominal, base, pad_mm, optic):
    x = LIVE.endpoint.describe(frames, nominal, base, pad_mm, optic)
    if x is None:
        return None
    datum = x["surface_mm"]
    # Estimate one latent stem and uncertainty in an observed, pre-action reference frame.
    origin = LIVE.reference.shifted_terminal(nominal, datum / 1000.)
    shared = LIVE.endpoint.describe(frames, origin, base, pad_mm, optic)
    return (datum, shared) if shared is not None else None


def feature(state, action_mm):
    datum, x = state
    return x | dict(surface_mm=x["surface_mm"] + datum - action_mm,
                    cylinder_mm=x["cylinder_mm"] + datum - action_mm)


def matched_rows(corpus, optic):
    result, unscored = [], []
    for r in corpus["rows"]:
        if r.get("features") is None:
            continue
        fs = [trial.PAIR.rgbd(Path(k)) for k in r["images"]]
        if (len(fs) != 2 or not fs[0]["stamp"] < fs[1]["stamp"] == r["feature_stamp_ns"] < r["planned_stamp_ns"] or
                type(r["contact"]) is not bool or not r["label_contact_file"]):
            raise ValueError("A physical contact target cannot be assigned by optics or by a final image alone")
        stage = context(fs, r["planned"], fs[-1]["base"], r["features"]["pad_mm"], optic)
        if stage is None:
            unscored.append(r["key"])
        else:
            result.append(r | dict(shared=feature(stage, 0.)))
    return result, unscored


def fit(rows, folder):
    folder.mkdir()
    fits = []
    for seed in LIVE.endpoint.SEEDS:
        model, mean, scale = LIVE.endpoint.train(rows, "contact", seed)
        np.savez_compressed(folder / f"contact_{seed}.npz", mean=mean.numpy(), scale=scale.numpy(),
                            **{k: v.detach().numpy() for k, v in model.state_dict().items()})
        fits.append((model, mean, scale))
    error = [r["features"]["cylinder_mm"] - r["features"]["pad_mm"] - r["physical_mm"] for r in rows]
    width = float(np.clip(np.sqrt(np.mean(np.square(error))), .08, 2.))
    save(folder / "training.json", dict(width_mm=width, keys=[r["key"] for r in rows],
                                       trees=sorted({r["tree"] for r in rows}), seeds=list(LIVE.endpoint.SEEDS)))
    return fits, width


def score(rows, fits):
    models, width = fits
    learned = np.mean([[o["score"] for o in LIVE.endpoint.predict(rows, w, "contact", calibrated=True)]
                       for w in models], axis=0).tolist()
    return learned, LIVE.baseline(rows, "cylinder_mm", width, True)


def shared_rows(rows):
    return [r | dict(features=r["shared"]) for r in rows]


def train(corpus_path, optic_path, roster, train_declaration, out):
    torch.set_num_threads(2)
    corpus, challenge, declared = map(read, (corpus_path, roster, train_declaration))
    trial.schedule(challenge)
    challenge_trees = {r["tree"] for r in challenge["cases"]}
    if challenge_trees & {r["tree"] for r in corpus["rows"]} or declared["seeds"] != list(LIVE.endpoint.SEEDS):
        raise ValueError("No query tree or runtime result may enter fitting")
    signed = corpus["inputs"] | challenge["inputs"] | fingerprints([corpus_path, optic_path, roster,
             train_declaration, Path(__file__), Path(LIVE.endpoint.__file__), Path(study.__file__)])
    require_hashes(signed)
    optic = LIVE.load_fit(optic_path)
    rows, unscored = matched_rows(corpus, optic)
    trained = [r for r in rows if r["fold"] == "train"]
    tested = [r for r in rows if r["fold"] == "test"]
    deploy_reference = [r for r in rows if r["key"] in declared["keys"]]
    out.mkdir(exist_ok=False, parents=True)
    plan = out / "sealed_plan.json"
    save(plan, dict(schema=SCHEMA, inputs=signed, challenged_roster=str(roster), optics=str(optic_path),
         original_split=[r["key"] for r in trained], test_keys=[r["key"] for r in tested], skipped=unscored,
         declared_training_keys=declared["keys"], fitted_for_challenge_keys=[r["key"] for r in deploy_reference],
         scope="Fit the identical V91 architecture, hyperparameters and labels on matched subsets; only transport "
               "the early features once and shift the metric center analytically. No live control or score-based "
               "changes to the already registered native batch."))
    old, shared = fit(trained, out / "per_candidate"), fit(shared_rows(trained), out / "same_context")
    fit(shared_rows(deploy_reference), out / "challenge_context")
    baseline, cylinder = score(tested, old)
    learned, analytic = score(shared_rows(tested), shared)
    predicted = {trial.CONTACT: baseline, trial.GEOMETRY: cylinder, METHOD: learned, GEOMETRY: analytic}
    files = [plan, *(f for f in out.glob("*/*") if f.is_file())]
    report = dict(schema=SCHEMA, inputs=signed | fingerprints(files), counts=dict(train=len(trained), test=len(tested),
                  challenge_fit=len(deploy_reference), unscored=len(unscored)), metrics=study.evaluate(tested, predicted),
                  rows=[dict(key=r["key"], tree=r["tree"], contact=r["contact"], physical_mm=r["physical_mm"],
                             scores={k: v[i] for k, v in predicted.items()}) for i, r in enumerate(tested)])
    save(out / "verified_training.json", report)
    print(json.dumps(dict(counts=report["counts"], metrics=report["metrics"])), flush=True)


def evaluate(modeldir, task, out):
    torch.set_num_threads(2)
    plan, report = modeldir / "sealed_plan.json", modeldir / "verified_training.json"
    native, pairs = task / "verified_native.json", task / "verified.json"
    p, trained, r, joined = map(read, (plan, report, native, pairs))
    if p["challenged_roster"] != str(task / "roster.json") or r["pending"] or joined["pending"]:
        raise ValueError("Use the complete originally registered physical comparison")
    folder = modeldir / "challenge_context"
    declaration = folder / "training.json"
    states = read(declaration)
    paths = [folder / f"contact_{s}.npz" for s in LIVE.endpoint.SEEDS]
    signed = trained["inputs"] | r["inputs"] | joined["inputs"] | fingerprints([plan, report, native, pairs, declaration, *paths])
    require_hashes(signed)
    optic = LIVE.load_fit(Path(p["optics"]))
    models = []
    for file in paths:
        model = LIVE.endpoint.Endpoint().eval()
        with np.load(file, allow_pickle=False) as f:
            model.load_state_dict({k: torch.from_numpy(f[k]) for k in model.state_dict()})
            models.append((model, torch.from_numpy(f["mean"]), torch.from_numpy(f["scale"])))
    native_by_id = {row["id"]: row for row in r["rows"]}
    results = []
    for group in joined["pairs"]:
        choices = []
        truth = {x["action"]: x["contact"] for x in group["rows"]}
        for episode in group["rows"]:
            origin = native_by_id[episode["id"]]
            d = origin.get("decision")
            if not d:
                continue
            if origin["tree"] in states["trees"]:
                raise ValueError("Development query tree is not excluded from fitting")
            frames = [trial.PAIR.rgbd(Path(k)) for k in d["frames"]]
            shared = context(frames, d["nominal"], d["base"], d["bias_m"] * 1000., optic)
            if shared is None:
                choices.append(dict(frame_run=episode["id"], predicted=None))
                continue
            actions = [dict(features=feature(shared, c["trim_m"] * 1000.)) for c in d["candidates"]]
            ls, gs = score(actions, (models, states["width_mm"]))
            pred = episode["shown_shadow"] | {k: dict(scores=v, option=int(np.argmax(v)) if abs(v[0] - v[1]) > 1e-6 else None)
                                              for k, v in ((METHOD, ls), (GEOMETRY, gs))}
            labels = {k: truth.get(v["option"]) if group["both_contacts_observed"] else None for k, v in pred.items()}
            choices.append(dict(frame_run=episode["id"], predicted=pred, observed_choices=labels))
        results.append(dict(park=group["park"], contrast=group["contact_contrast"], comparison=choices))
    save(out, dict(schema=SCHEMA, inputs=signed, rows=results,
         scope="Frozen models on the same fresh pre-action frames. Count a paired outcome only where both physically "
               "executed native closures are verified; preserve this challenge-selection bias."))
    print(json.dumps([dict(park=r["park"], contrast=r["contrast"], actions=[
          {k: v["option"] for k, v in (c["predicted"] or {}).items()} for c in r["comparison"]]) for r in results]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("train", "evaluate"))
    for k in ("corpus", "optics", "roster", "declared", "output", "modeldir", "task"):
        p.add_argument("--" + k, type=lambda s: Path(s).resolve())
    a = p.parse_args()
    if a.command == "train":
        train(a.corpus, a.optics, a.roster, a.declared, a.output)
    else:
        evaluate(a.modeldir, a.task, a.output)
