"""Learn directional reliability from geometrically matched onboard appearance pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .catalog import file_hash
from .chain_features import FEATURE_SIZE, bake_observation, candidate_features
from .chain_learning import BODY_SCHEMA, REPEAT_SCHEMA, STAGES, Scorer
from .chain_sweep import (APPROACH_SIZE, SCHEMA, SWEEP_SIZE, SweepView, shoulder_in_base)
from .chain_train import SweepModel
from .repeat_study import compare, make_predictors, read, save_new, training_loss, validate_probes


VARIANTS = ("bare_only", "body_only", "paired_supervised", "paired_consistency")
FOLDS = ("train", "validation")
VIEWS = ("bare", "body")


def from_camera(frame, base, shoulder, angles):
    if not np.allclose(frame["measured_base"], base, atol=1e-5, rtol=0.):
        raise ValueError("Paired image does not match the frozen robot pose")
    rgb, depth, camera, cue = [frame[field] for field in ("rgb", "depth_m", "camera_in_base", "target_uv")]
    fov = float(frame["fov"])
    baked = bake_observation(rgb, depth, cue, camera, fov)
    sweep = SweepView(rgb, depth, camera, fov, baked[0], baked[1])
    up = Rotation.from_quat(base[3:]).inv().apply([0., 0., 1.])
    return np.stack([sweep.features(candidate_features(*baked, shoulder, up, *angle), shoulder, up, *angle)
                     for angle in angles])


def load_body(root, urdf, folds):
    capture = root / "protocol.json"
    config = read(capture)
    if config["schema"] != BODY_SCHEMA or config["variants"] != list(VIEWS):
        raise ValueError("Unsupported paired camera schema")
    repeat_path = Path(config["repeat_protocol"])
    repeat = read(repeat_path)
    if (repeat["schema"] != REPEAT_SCHEMA or repeat["method"] != "fixed_stowed_state" or
            file_hash(repeat_path) != config["repeat_protocol_sha256"]):
        raise ValueError("The paired camera file and fixed planning outcomes do not agree")
    registered = {job["id"]: job for job in repeat["jobs"]}
    indexes = [root / view / "records.json" for view in VIEWS]
    logs = [read(file) for file in indexes]
    hashes = {str(p): file_hash(p) for p in [capture, repeat_path, urdf, *indexes]}
    shoulder = shoulder_in_base(urdf)
    groups = []
    for job in config["jobs"]:
        if job["split"] not in folds:
            continue
        key = job["id"]
        if job != registered[key]:
            raise ValueError(f"Camera pose does not match the planned pose for {key}")
        labels_file = repeat_path.parent / "records" / f"{key}.json"
        label_record = read(labels_file)
        if any(label_record[field] != value for field, value in job.items()):
            raise ValueError(f"Planning record does not match {key}")
        hashes[str(labels_file)] = file_hash(labels_file)
        y, cost = validate_probes(label_record["probes"], repeat["angles"], repeat["rounds"])
        row = dict(id=key, tree=job["tree"], split=job["split"], y=y, cost=cost, x=None, bare=None, pixel_shift=None)
        same_calibration = []
        valid_depth = []
        for view, log, field in zip(VIEWS, logs, ("bare", "x"), strict=True):
            record = log[key]
            if not record["usable"]:
                continue
            path = root / view / f"{key}.npz"
            digest = file_hash(path)
            if record.get("frame") != path.name or record["sha256"] != digest:
                raise ValueError(f"A camera capture changed: {path}")
            hashes[str(path)] = digest
            with np.load(path, allow_pickle=False) as frame:
                row[field] = from_camera(frame, job["base"], shoulder, repeat["angles"])
                same_calibration.append(np.r_[frame["camera_in_base"], frame["target_uv"], frame["fov"]])
                valid_depth.append(frame["depth_m"])
        if len(same_calibration) == 2:
            if not np.allclose(*same_calibration, atol=1e-6, rtol=0.):
                raise ValueError("Paired angles changed camera intrinsics, extrinsics or cue")
            a, b = valid_depth
            valid = np.isfinite(a) & np.isfinite(b)
            changed = np.isfinite(a) ^ np.isfinite(b)
            changed[valid] = np.abs(a[valid]-b[valid]) > .02
            row["pixel_shift"] = float(changed.mean())
        groups.append(row)
    if not all(any(g["split"] == fold for g in groups) for fold in folds):
        raise ValueError("Missing paired camera fold")
    return groups, repeat, hashes


def support_weights(bare, body):
    region = FEATURE_SIZE+APPROACH_SIZE
    approach_delta = (bare[..., FEATURE_SIZE:region]-body[..., FEATURE_SIZE:region]).abs().mean(dim=-1)
    loaded_delta = (bare[..., region:]-body[..., region:]).abs().mean(dim=-1)
    # Robotic self-occlusion can remove useful depth evidence; do not force equally confident logits there.
    approach, loaded = torch.exp(-8*approach_delta), torch.exp(-8*loaded_delta)
    return torch.stack((approach, loaded, loaded, torch.minimum(approach, loaded)), dim=-1)


def consistency(logits_bare, logits_body, support, labels):
    compared = support*(labels >= 0).any(dim=1)
    disagreement = (logits_bare.sigmoid()-logits_body.sigmoid()).square()
    return (compared*disagreement).sum()/compared.sum().clamp_min(1.)


def fit(args):
    groups, repeat, fingerprints = load_body(args.views.resolve(), args.urdf.resolve(), FOLDS)
    declared_train = {g["tree"] for g in groups if g["split"] == "train"}
    declared_validation = {g["tree"] for g in groups if g["split"] == "validation"}
    if declared_train & declared_validation:
        raise ValueError("The same tree must not be used for training and validation")
    train = [g for g in groups if g["split"] == "train" and g["x"] is not None and g["bare"] is not None]
    if not train:
        raise ValueError("No common train poses with both rendered observations")
    bare, body = [torch.from_numpy(np.stack([g[name] for g in train])) for name in ("bare", "x")]
    y = torch.from_numpy(np.stack([g["y"] for g in train]))
    if not (y == 1).all(dim=-1).any() or not (y == 0).any():
        raise ValueError("Matched input poses must contain both complete and failed planning chains")
    support = support_weights(bare, body)
    args.output.mkdir(parents=True, exist_ok=False)
    variants = {}
    for mode in VARIANTS:
        torch.manual_seed(args.seed)
        model = SweepModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.01)
        for _ in range(args.epochs):
            optimizer.zero_grad(set_to_none=True)
            logits = {}
            for name, features in (("bare", bare), ("body", body)):
                if mode == ("body_only" if name == "bare" else "bare_only"):
                    continue
                logits[name] = model(features.flatten(0, 1)).reshape(*features.shape[:2], len(STAGES))
            loss = torch.stack([training_loss(value, y, "repeat_listwise") for value in logits.values()]).mean()
            if mode == "paired_consistency":
                loss = loss+.5*consistency(logits["bare"], logits["body"], support, y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss: {mode}")
            loss.backward()
            optimizer.step()
        weights = args.output / f"{mode}.npz"
        np.savez_compressed(weights, schema=SCHEMA, method="chain", angles=repeat["angles"],
                            **{k: v.detach().numpy() for k, v in model.state_dict().items()})
        variants[mode] = dict(file=weights.name, sha256=file_hash(weights), loss=float(loss.detach()))
    generators = make_predictors({name: args.output / row["file"] for name, row in variants.items()})
    # Reuse the repeat evaluator's comparison baseline without changing its fixed-budget conventions.
    generators["single_chain"] = generators.pop("bare_only")
    validation = compare([g for g in groups if g["split"] == "validation"], generators, args.seed)
    changed = [g["pixel_shift"] for g in groups if g["pixel_shift"] is not None]
    info = dict(method="onboard_depth_support_weighted_counterfactual_consistency", variants=variants,
                validation=validation, validation_single_chain_ref="bare_only", seed=args.seed, epochs=args.epochs,
                declared_train_trees=sorted(declared_train), declared_validation_trees=sorted(declared_validation),
                train_stations=len(train), train_trees=len({g["tree"] for g in train}),
                train_repeated_requests=int(y.shape[0]*y.shape[1]*y.shape[2]), train_positive_requests=int((y == 1).all(dim=-1).sum()),
                matched_pairs_with_depth_change=sum(v > 0 for v in changed), median_changed_pixel_fraction=float(np.median(changed)),
                minimum_sweep_support=float(support.min()), input_sha256=fingerprints)
    save_new(args.output / "training.json", info)
    compact = {k: v for k, v in info.items() if k not in ("input_sha256", "validation")}
    compact["validation_budget_3"] = {name: item["by_budget"]["3"]["verified"] for name, item in validation["methods"].items()}
    print(json.dumps(compact), flush=True)


def replay(args):
    fitted = read(args.fit / "training.json")
    paths = {name: args.fit / row["file"] for name, row in fitted["variants"].items()}
    for name, path in paths.items():
        if file_hash(path) != fitted["variants"][name]["sha256"]:
            raise ValueError("Frozen body transfer checkpoint changed")
    if args.reference is not None:
        paths["earlier_repeat_flat"] = args.reference.resolve()
    scorers = {name: Scorer(path) for name, path in paths.items()}
    report = []
    for run in args.run:
        harvest_path = run / "harvest.json"
        events = read(harvest_path)["events"]
        native = [e["site"] for e in events if e["event"] == "paper_target_preselected"]
        views = [e.get("view_source", "wrist") for e in events if e["event"] == "chain_ranked_live_frame"]
        passed = {tuple(e["angle"]) for e in events if e["event"] == "chain_candidate_verified" and e["labels"] == [1]*4}
        if len(native) != 1 or not passed or len(views) != 1 or views[0] not in ("overview", "wrist"):
            raise ValueError("Use a live record with a positive plan and one checked camera view")
        file = run / f"chain_{views[0]}_view.npz"
        with np.load(file, allow_pickle=False) as raw:
            x, angles = raw["features"], raw["angles"].tolist()
            if raw["schema"].item() != SCHEMA or x.shape != (len(angles), SWEEP_SIZE):
                raise ValueError("Unexpected live onboard features")
        variants = {}
        for name, model in scorers.items():
            if model.angles != angles:
                raise ValueError("Different angle choices would confound the replay")
            scores = model.score(x)
            order = np.argsort(-scores, kind="stable").tolist()
            variants[name] = dict(ranks=[i+1 for i, j in enumerate(order) if tuple(angles[j]) in passed], order=order)
        report.append(dict(run=str(run.resolve()), site=native[0], view_source=views[0],
                           verified_directions=sorted(passed), models=variants,
                           raw_frame_sha256=file_hash(file), harvest_sha256=file_hash(harvest_path)))
    save_new(args.output, dict(method="Rank only on the same live RGB-D arrays; not an on-policy outcome",
                              weights_sha256={name: file_hash(path) for name, path in paths.items()}, runs=report))
    print(json.dumps([{key: row[key] for key in ("site", "view_source", "verified_directions")} |
                      {"ranks": {name: m["ranks"] for name, m in row["models"].items()}} for row in report]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="command", required=True)
    train = modes.add_parser("fit")
    for field in ("views", "urdf", "output"):
        train.add_argument("--"+field, type=Path, required=True)
    train.add_argument("--epochs", type=int, default=150)
    train.add_argument("--seed", type=int, default=163)
    evaluate = modes.add_parser("replay")
    evaluate.add_argument("--run", type=Path, action="append", required=True)
    for field in ("fit", "output", "reference"):
        evaluate.add_argument("--"+field, type=Path, required=field != "reference")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.command == "fit":
        if not 1 <= args.epochs <= 1000 or args.seed < 0:
            parser.error("Invalid training budget")
        fit(args)
    else:
        replay(args)


if __name__ == "__main__":
    main()
