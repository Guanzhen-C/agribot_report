"""Fit matched-budget ablations for counterfactual full-chain feasibility rankings."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from .catalog import file_hash
from .chain_features import FEATURE_SIZE, GEOMETRY_SIZE, SCHEMA, bake_observation
from .chain_learning import METHODS, STAGES, Scorer, counterfactual_pairs, matched_stage_pairs, validate_labels
from .chain_sweep import (APPROACH_SIZE, APPROACH_WIDTH, PROBE_FOV, RETREATS, RETREAT_SIZE, RETREAT_WIDTH,
                          SCHEMA as SWEEP_SCHEMA, SWEEP_SIZE, SweepView, shoulder_in_base)


def load_jobs(dataset, shoulder=None, *, read_splits=None):
    file = dataset / "protocol.json"
    protocol = json.loads(file.read_text())
    if protocol["features"] != SCHEMA or protocol["stages"] != list(STAGES):
        raise ValueError("Unsupported frozen collection protocol")
    rows, stations, ownership = [], {}, defaultdict(set)
    for job in protocol["jobs"]:
        site, key = job["site"], job["id"]
        ownership[job["tree"]].add(job["split"])
        record = dataset / "records" / f"{key}.json"
        stations[key] = dict(split=job["split"], tree=job["tree"], available=False, geometry_reachable=False,
                             first_approach_complete=False, first_approach_escape_failed=False, by_angle={})
        if (read_splits is not None and job["split"] not in read_splits) or not record.is_file():
            continue
        observed = json.loads(record.read_text())
        if any(observed.get(k) != v for k, v in job.items()):
            raise ValueError(f"Observation is not from the frozen station: {key}")
        if [c["angle"] for c in observed["candidates"]] != protocol["angles"]:
            raise ValueError(f"Incomplete or modified candidate budget: {key}")
        stations[key]["available"] = True
        first_approach = True
        sweep = None
        if shoulder is not None and any(candidate["x"] is not None for candidate in observed["candidates"]):
            with np.load(record.with_suffix(".npz"), allow_pickle=False) as saved:
                rgb, depth, camera, uv = [saved[field] for field in ("rgb", "depth_m", "camera_in_base", "target_uv")]
            center, cloud, _ = bake_observation(rgb, depth, uv, camera, PROBE_FOV)
            sweep = SweepView(rgb, depth, camera, PROBE_FOV, center, cloud)
            up = Rotation.from_quat(job["base"][3:]).inv().apply([0., 0., 1.])
        for candidate in observed["candidates"]:
            y = validate_labels(candidate["labels"])
            stations[key]["by_angle"][tuple(candidate["angle"])] = y
            stations[key]["geometry_reachable"] |= all(v == 1 for v in y)
            if first_approach and y[0] == 1:
                stations[key]["first_approach_complete"] = all(v == 1 for v in y)
                stations[key]["first_approach_escape_failed"] = y[1] == 0
                first_approach = False
            if candidate["x"] is None:
                continue
            x = np.asarray(candidate["x"], dtype=np.float32)
            if x.shape != (FEATURE_SIZE,) or not np.isfinite(x).all():
                raise ValueError(f"Invalid feature in {key}")
            row = dict(station=key, site=site, tree=job["tree"], split=job["split"], x=x, y=y, angle=candidate["angle"])
            if sweep is not None:
                row["sweep_x"] = sweep.features(x, shoulder, up, *candidate["angle"])
            rows.append(row)
    if any(len(folds) != 1 for folds in ownership.values()):
        raise ValueError("A fruit tree appears in multiple experimental folds")
    return rows, stations, file_hash(file)


class ChainModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.voxels1 = nn.Linear(GEOMETRY_SIZE, 64)
        self.voxels2 = nn.Linear(64, 32)
        self.kinematics = nn.Linear(FEATURE_SIZE-GEOMETRY_SIZE, 16)
        self.fusion = nn.Linear(48, 32)
        self.output = nn.Linear(32, len(STAGES))

    def common_features(self, x):
        voxels = F.relu(self.voxels2(F.relu(self.voxels1(x[:, :GEOMETRY_SIZE]))))
        kin = F.relu(self.kinematics(x[:, GEOMETRY_SIZE:FEATURE_SIZE]))
        return F.relu(self.fusion(torch.cat((voxels, kin), dim=1)))

    def forward(self, x):
        return self.output(self.common_features(x))


class SweepModel(ChainModel):
    def __init__(self):
        super().__init__()
        self.approach_profile = nn.Linear(APPROACH_SIZE, APPROACH_WIDTH)
        self.retreat_profile = nn.Linear(RETREAT_SIZE, RETREAT_WIDTH)
        self.approach_residual = nn.Linear(32+APPROACH_WIDTH, 1)
        self.loaded_residual = nn.Linear(32+RETREAT_WIDTH, 2)
        for layer in (self.approach_residual, self.loaded_residual):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        common = self.common_features(x)
        logits = self.output(common)
        paths = FEATURE_SIZE+APPROACH_SIZE
        incoming = F.relu(self.approach_profile(x[:, FEATURE_SIZE:paths]))
        outgoing = F.relu(self.retreat_profile(x[:, paths:].reshape(len(x), len(RETREATS), RETREAT_SIZE))).amax(dim=1)
        approach = self.approach_residual(torch.cat((common, incoming), dim=1))
        loaded = self.loaded_residual(torch.cat((common, outgoing), dim=1))
        return logits+torch.cat((approach, loaded, torch.zeros_like(approach)), dim=1)


def full_log_prob(logits, method):
    if method in ("approach", "flat"):
        return F.logsigmoid(logits[:, 0])
    return F.logsigmoid(logits).sum(dim=1)


def station_choices(stations, labels):
    groups = defaultdict(list)
    for i, station in enumerate(stations):
        groups[station].append(i)
    full = np.all(labels == 1, axis=1)
    groups = [ids for ids in groups.values() if full[ids].any() and not full[ids].all()]
    index = np.full((len(groups), max(map(len, groups), default=0)), -1)
    for i, group in enumerate(groups):
        index[i, :len(group)] = group
    return torch.from_numpy(index)


def listwise_loss(log_scores, labels, groups):
    if not len(groups):
        return log_scores.new_zeros(())
    eligible = groups >= 0
    take = groups.clamp_min(0)
    full = torch.all(labels[take] == 1, dim=-1) & eligible
    scores = log_scores[take]/.65
    choices = scores.masked_fill(~eligible, -torch.inf)
    correct = scores.masked_fill(~full, -torch.inf)
    return (torch.logsumexp(choices, dim=1)-torch.logsumexp(correct, dim=1)).mean()


def loss_for(logits, labels, method, pairs, matched_pairs=None, groups=None):
    if method in ("approach", "flat"):
        target = labels[:, 0] if method == "approach" else torch.all(labels == 1, dim=1).float()
        return F.binary_cross_entropy_with_logits(logits[:, 0], target)
    mask = labels >= 0
    losses = F.binary_cross_entropy_with_logits(logits, labels.clamp_min(0), reduction="none")
    parts = torch.sum(losses*mask, dim=0)/torch.clamp_min(mask.sum(dim=0), 1)
    loss = parts[mask.any(dim=0)].mean()
    if method in ("paired", "budget") and len(pairs):
        scores = full_log_prob(logits, method)
        # Different outcomes at fixed fruit identity teach base-pose and payload sensitivity.
        loss = loss+.45*F.softplus(.5-scores[pairs[:, 0]]+scores[pairs[:, 1]]).mean()
    if method == "budget":
        scores = full_log_prob(logits, method)
        loss = loss+.5*listwise_loss(scores, labels, groups)
        if len(matched_pairs):
            loss = loss+.25*F.softplus(.5-scores[matched_pairs[:, 0]]+scores[matched_pairs[:, 1]]).mean()
    return loss


def as_tensors(rows, sweep=False):
    if rows:
        key = "sweep_x" if sweep else "x"
        return torch.from_numpy(np.stack([r[key] for r in rows])), torch.tensor([r["y"] for r in rows], dtype=torch.float32)
    return torch.empty((0, SWEEP_SIZE if sweep else FEATURE_SIZE)), torch.empty((0, len(STAGES)))


def metrics(rows, trained, stations, seed):
    positives = np.array([all(y == 1 for y in row["y"]) for row in rows], dtype=bool)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["station"]].append(i)
    chosen = [max(group, key=lambda i: trained[i]) for group in groups.values()]
    top3 = [sorted(group, key=lambda i: -trained[i])[:3] for group in groups.values()]
    hard = np.array([row["y"][0] == 1 and row["y"][1] == 0 for row in rows], dtype=bool)
    pair = counterfactual_pairs([row["station"] for row in rows], [row["site"] for row in rows],
                                np.array([row["y"] for row in rows]), seed=seed)
    pair_win = (trained[pair[:, 0]] > trained[pair[:, 1]])
    return dict(candidates=len(rows), complete_labels=int(positives.sum()), hard_escape_negatives=int(hard.sum()),
                brier=float(np.mean((trained-positives)**2)) if len(rows) else None,
                stations_planned=len(stations), stations_collected=sum(item["available"] for item in stations),
                stations_with_candidate=len(groups), stations_with_complete_geometry=sum(item["geometry_reachable"] for item in stations),
                first_approach_planner_complete=sum(item["first_approach_complete"] for item in stations),
                first_approach_planner_escape_failed=sum(item["first_approach_escape_failed"] for item in stations),
                top1_complete=sum(bool(positives[i]) for i in chosen), top3_any_complete=sum(any(positives[i] for i in ids) for ids in top3),
                top1_approach_but_escape_failed=sum(bool(hard[i]) for i in chosen),
                evaluated_counterfactual_pairs=len(pair), correctly_ranked_pairs=int(pair_win.sum()),
                station_success_fraction=sum(bool(positives[i]) for i in chosen)/len(stations) if stations else None)


def train(args):
    torch.set_num_threads(2)
    folds = ("train", "validation", "development")
    if not args.defer_test:
        folds += ("test_unseen_tree",)
    shoulder = shoulder_in_base(args.sweep_urdf) if args.sweep_urdf else None
    rows, stations, digest = load_jobs(args.dataset, shoulder, read_splits=folds)
    missing = sum(not item["available"] for item in stations.values() if item["split"] in folds)
    if missing and not args.pilot:
        raise ValueError(f"{missing} stations are uncollected. Only --pilot permits a partial catalogue.")
    train_folds = ("train", "development") if args.pilot or args.include_development else ("train",)
    train_rows = [row for row in rows if row["split"] in train_folds]
    supplementary = {}
    claimed_trees = {station["tree"] for station in stations.values()}
    for source in args.supplement:
        extra, extra_stations, extra_digest = load_jobs(source, shoulder, read_splits=train_folds)
        used = [row for row in extra if row["split"] in train_folds]
        extra_trees = {row["tree"] for row in used}
        if extra_trees & claimed_trees or set(extra_stations) & set(stations):
            raise ValueError("Supplementary training overlaps a previously declared station or tree")
        claimed_trees.update(extra_trees)
        train_rows.extend(used)
        supplementary[str(source.resolve())] = dict(protocol_sha256=extra_digest, candidates=len(used))
    _, y = as_tensors(train_rows)
    if not len(y) or not torch.any(torch.all(y == 1, dim=1)) or not torch.any(y == 0):
        raise ValueError("Need observed complete and incomplete chains before fitting a model")
    pairs = counterfactual_pairs([row["station"] for row in train_rows], [row["site"] for row in train_rows],
                                 y.numpy(), seed=args.seed)
    if not len(pairs) and not args.pilot:
        raise ValueError("No same-fruit, cross-station escape-failure pairs in training")
    pair_indices = torch.from_numpy(pairs)
    station_ids, site_ids, angles = ([row[key] for row in train_rows] for key in ("station", "site", "angle"))
    matched = torch.from_numpy(matched_stage_pairs(station_ids, site_ids, angles, y.numpy(), seed=args.seed))
    groups = station_choices(station_ids, y.numpy())
    runtime_angles = json.loads((args.dataset / "protocol.json").read_text())["angles"]
    args.output.mkdir(parents=True, exist_ok=False)
    results = dict(protocol_sha256=digest, dataset=str(args.dataset.resolve()), pilot=args.pilot,
                   objective="conditional_chain_with_same_fruit_payload_escape_ranking",
                   epochs=args.epochs, seed=args.seed, learning_rate=.0015, train_candidates=len(train_rows),
                   train_sites=len({row["site"] for row in train_rows}), train_folds=dict(Counter(row["split"] for row in train_rows)),
                   paired_examples=len(pairs), matched_stage_pairs=len(matched), listwise_stations=len(groups),
                   supplementary=supplementary, test_deferred=args.defer_test, variants={})
    variants = [(name, name, SCHEMA) for name in METHODS]
    if shoulder is not None:
        results["sweep_urdf"] = dict(path=str(args.sweep_urdf.resolve()), sha256=file_hash(args.sweep_urdf),
                                     shoulder_in_base=shoulder.tolist())
        variants.append(("sweep_budget", "budget", SWEEP_SCHEMA))
    for key, method, schema in variants:
        sweep = schema == SWEEP_SCHEMA
        x, _ = as_tensors(train_rows, sweep)
        torch.manual_seed(args.seed)
        model = SweepModel() if sweep else ChainModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.01)
        losses = []
        for _ in range(args.epochs):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_for(logits, y, method, pair_indices, matched, groups)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss: {method}")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        weights = args.output / f"{key}.npz"
        np.savez_compressed(weights, schema=schema, method=method, angles=runtime_angles,
                            **{key: tensor.detach().numpy() for key, tensor in model.state_dict().items()})
        scorer = Scorer(weights)
        summary = dict(initial_loss=losses[0], final_loss=losses[-1], weights_sha256=file_hash(weights),
                       parameters=sum(parameter.numel() for parameter in model.parameters()), schema=schema, folds={})
        for split in folds:
            fold = [row for row in rows if row["split"] == split]
            xx, _ = as_tensors(fold, sweep)
            stats = metrics(fold, scorer.score(xx.numpy()), [item for item in stations.values() if item["split"] == split], args.seed)
            summary["folds"][split] = stats
        results["variants"][key] = summary
        print(json.dumps(dict(variant=key, method=method, **summary)), flush=True)
    (args.output / "training.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--seed", type=int, default=1120)
    parser.add_argument("--pilot", action="store_true", help="Diagnostic fit only; permit partial development data")
    parser.add_argument("--include-development", action="store_true",
                        help="Include the non-held-out measured calibration trees in the training fold")
    parser.add_argument("--supplement", type=Path, action="append", default=[],
                        help="Add training only from a separate cohort with disjoint trees")
    parser.add_argument("--sweep-urdf", type=Path, help="Add the RGB-D sweep architecture using the source Lite6 calibration")
    parser.add_argument("--defer-test", action="store_true", help="Do not read held-out records during fitting")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    train(args)


if __name__ == "__main__":
    main()
