"""Audit a common threshold and autonomous target proposals on the mounted cohort."""

import argparse
from collections import defaultdict
import math
from pathlib import Path

import numpy as np
import torch

from .catalog import file_hash
from .fruit_pair_study import data_for_mounted, measure, paired_delta
from .fruit_target import LITE6_SHOULDER, candidates
from .fruit_viewnet import ViewNet
from .joint_stations import read, save


def chooser(probability, depth, camera, fov, threshold):
    return next((row for row in candidates(probability, depth, camera, fov, LITE6_SHOULDER, threshold) if row["coarse_reach"]), None)


def label_at_choice(choice, labels):
    if choice is None:
        return 0
    u, v = choice["uv"]
    local = labels[v-3:v+4, u-3:u+4]
    vals, counts = np.unique(local[local > 0], return_counts=True)
    return int(vals[np.argmax(counts)]) if len(vals) else 0


def target_measure(rows):
    return measure(rows) | dict(proposed=sum(r["proposed"] for r in rows), backed=sum(r["labelled_instance"] > 0 for r in rows),
                                requested_match=sum(r["requested_match"] for r in rows), empty_proposed=sum(r["empty_proposed"] for r in rows))


@torch.no_grad()
def evaluate(args):
    fit = read(args.fit / "summary.json")
    protocol = read(args.fit / "protocol.json")
    if (file_hash(args.fit / "corpus.json"), file_hash(args.mounted / "protocol.json"), file_hash(args.mounted / "summary.json")) != (
            protocol["corpus_sha256"], protocol["mounted_protocol_sha256"], protocol["mounted_summary_sha256"]):
        raise ValueError("An input to the recorded ablation changed")
    data, planned, _ = data_for_mounted(args.mounted, read(args.fit / "corpus.json"))
    meta = read(args.mounted / "summary.json")["records"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    geometry = []
    for _, _, _, row in data:
        record = meta[row["id"]]
        with np.load(args.mounted / record["native"]["file"], allow_pickle=False) as yes, np.load(
                args.mounted / record["empty"]["file"], allow_pickle=False) as no, np.load(
                args.mounted / record["mask"], allow_pickle=False) as label:
            geometry.append((yes["camera_in_base"], yes["fov"].item(), yes["depth_m"], no["depth_m"],
                             label["instances"], label["target_ordinal"].item()))
    audits, model = [], ViewNet().to(device).eval()
    for run in fit["runs"]:
        weights = args.fit / run["checkpoint"]
        if file_hash(weights) != run["checkpoint_sha256"]:
            raise ValueError("Frozen detector checkpoint changed")
        model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
        records = []
        for lo in range(0, len(data), 12):
            batch = data[lo:lo+12]
            x = torch.from_numpy(np.concatenate([row[0] for row in batch])).to(device=device, dtype=torch.float32)
            p = model(x).sigmoid()[:, 0].cpu().numpy().reshape(len(batch), 2, 120, 160)
            for (py, pn), (_, base_labels, target, row), scene in zip(p, batch, geometry[lo:lo+12], strict=True):
                cam, fov, depth, empty, label, ordinal = scene
                y, n = (a >= args.threshold for a in (py, pn))
                choice = chooser(py, depth, cam, fov, args.threshold)
                agreement = label_at_choice(choice, label)
                records.append(dict(row, tp=int((y & base_labels).sum()), fp=int((y & ~base_labels).sum()+n.sum()),
                                    fn=int((~y & base_labels).sum()), empty_positive=bool(n.sum() >= 12),
                                    target_visible=bool(target.sum() >= 12), target_hit=bool(target.sum() >= 12 and (y & target).sum() >= .25*target.sum()),
                                    proposed=choice is not None, labelled_instance=agreement, requested_match=agreement == ordinal,
                                    empty_proposed=chooser(pn, empty, cam, fov, args.threshold) is not None,
                                    choice=choice))
        audits.append(dict(mode=run["mode"], seed=run["seed"], checkpoint_sha256=run["checkpoint_sha256"],
                           mounted=target_measure(records), strict=target_measure([r for r in records if not r["seen_neighbours"]]),
                           records=records))
    buckets = defaultdict(list)
    for row in audits:
        buckets[row["mode"]].append(row["mounted"])
    grouped = {name: {k: sum(x[k] for x in rows)/len(rows) for k in rows[0]} for name, rows in buckets.items()}
    intervals = [paired_delta(audits, "shuffled", "matched", strict) for strict in (False, True)]
    save(args.output, dict(fit_sha256=file_hash(args.fit / "summary.json"), threshold=args.threshold, planned=planned,
         measured=grouped, runs=audits, intervals=intervals,
         scope="Common threshold sensitivity audit. Proposed pixels are matched against rendered instance masks after scoring."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "mounted", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=.65)
    args = parser.parse_args()
    if not math.isfinite(args.threshold) or not 0. < args.threshold < 1.:
        parser.error("Use a threshold strictly between zero and one")
    torch.set_num_threads(2)
    evaluate(args)


if __name__ == "__main__":
    main()
