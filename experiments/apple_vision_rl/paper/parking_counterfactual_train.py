"""Fit the full-chain ranker on source-view to destination-parking interventions."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .catalog import file_hash
from .chain_learning import validate_labels
from .chain_sweep import SCHEMA, shoulder_in_base
from .chain_train import SweepModel, full_log_prob, listwise_loss, loss_for, station_choices
from .collect import read
from .parking_counterfactual import has_view, proposal_view, site_records, transported_features


def train(args):
    torch.set_num_threads(2)
    prior = read(args.fit / "training.json")
    frozen = args.dataset / "protocol.json"
    protocol = read(frozen)
    initial = args.fit / "sweep_budget.npz"
    calibration = prior["sweep_urdf"]
    if (prior["pilot"] or file_hash(frozen) != prior["protocol_sha256"] or
            file_hash(initial) != prior["variants"]["sweep_budget"]["weights_sha256"] or
            file_hash(Path(calibration["path"])) != calibration["sha256"]):
        raise ValueError("Need the matched non-pilot direction checkpoint and calibrations")
    shoulder = shoulder_in_base(Path(calibration["path"]))
    sources = [(args.dataset, protocol)]
    for source, data in prior["supplementary"].items():
        source = Path(source)
        config = source / "protocol.json"
        other = read(config)
        if file_hash(config) != data["protocol_sha256"] or other["catalog_sha256"] != protocol["catalog_sha256"]:
            raise ValueError("Supplement no longer matches the sealed cohort")
        sources.append((source, other))
    x, y, stations, views = [], [], [], []
    heldout = {job["tree"] for job in protocol["jobs"] if job["split"] not in ("train", "development")}
    claimed = set()
    for root, settings in sources:
        trees = {job["tree"] for job in settings["jobs"] if job["split"] in ("train", "development")}
        if trees & (heldout | claimed):
            raise ValueError("Training trees overlap a declared independent fold or other source")
        claimed.update(trees)
        for site, records in site_records(root, settings, ("train", "development")).items():
            for first in filter(has_view, records):
                source_view, rgbd = proposal_view(root, first)
                for dest in records:
                    if math.dist(first["base"][:2], dest["base"][:2]) > args.max_shift:
                        continue
                    points, _ = transported_features(rgbd, source_view, first["base"], dest["base"], shoulder, settings["angles"])
                    x.extend(points)
                    y.extend(validate_labels(c["labels"]) for c in dest["candidates"])
                    stations.extend([(root.name, first["id"], dest["id"])]*len(points))
                    views.extend([(root.name, site, first["id"])]*len(points))
    x, y = torch.from_numpy(np.stack(x)), torch.tensor(y, dtype=torch.float32)
    if not torch.any(torch.all(y == 1, dim=1)) or not torch.any(y == 0):
        raise ValueError("Need both outcomes on the training interventions")
    by_station, by_view = station_choices(stations, y.numpy()), station_choices(views, y.numpy())
    if not len(by_view):
        raise ValueError("No informative intervention lists")
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(protocol_sha256=file_hash(frozen), source_model_sha256=file_hash(initial),
                  train_examples=len(y), complete_labels=int(torch.all(y == 1, dim=1).sum()),
                  station_lists=len(by_station), source_view_lists=len(by_view), train_trees=len(claimed),
                  max_shift_m=args.max_shift, epochs=args.epochs, variants={},
                  scope="Only training-fold source views and planning labels; no evaluated station imagery or outcomes fitted.")
    weights = np.load(initial, allow_pickle=False)
    for method in ("transport_chain", "transport_park"):
        torch.manual_seed(1126)
        model = SweepModel()
        model.load_state_dict({key: torch.from_numpy(weights[key]) for key in model.state_dict()})
        optim = torch.optim.AdamW(model.parameters(), lr=.0006, weight_decay=.01)
        empty = torch.empty((0, 2), dtype=torch.long)
        for epoch in range(args.epochs):
            optim.zero_grad(set_to_none=True)
            logits = model(x)
            prediction = full_log_prob(logits, "budget")
            loss = loss_for(logits, y, "chain", empty)+.5*listwise_loss(prediction, y, by_station)
            if method == "transport_park":
                loss = loss+.5*listwise_loss(prediction, y, by_view)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss in the parked-frame transfer fit")
            loss.backward()
            optim.step()
            if epoch == 0:
                initial_loss = float(loss.detach())
        out = args.output / (method+".npz")
        np.savez_compressed(out, schema=SCHEMA, method="budget", angles=protocol["angles"],
                            **{key: value.detach().numpy() for key, value in model.state_dict().items()})
        report["variants"][method] = dict(sha256=file_hash(out), initial_loss=initial_loss, final_loss=float(loss.detach()))
    weights.close()
    (args.output / "parking_fit.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "fit", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--max-shift", type=float, default=.60)
    args = parser.parse_args()
    if args.epochs < 1 or not 0. < args.max_shift <= 2.:
        parser.error("Invalid optimizer budget or nearby parking radius")
    train(args)


if __name__ == "__main__":
    main()
