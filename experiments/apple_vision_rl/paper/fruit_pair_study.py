"""Equal-count shuffled and matched negatives with an aligned intervention loss."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .catalog import file_hash
from .fruit_viewnet import THRESHOLDS, ViewNet, assess, image_tensor, load_data, objective, shifted
from .joint_stations import read, save


MODES = ("shuffled", "matched", "intervention")
FOREGROUND_WEIGHT, BACKGROUND_WEIGHT = .20, .08


def intervention_loss(logits, present, removed, mask):
    a, b = logits.chunk(2, dim=0)
    stable_rgb = (present[:, :3]-removed[:, :3]).abs().amax(dim=1, keepdim=True) < .05
    stable_depth = (present[:, 3:]-removed[:, 3:]).abs().amax(dim=1, keepdim=True) < .007
    outside = F.max_pool2d(mask, 5, stride=1, padding=2) < .5
    stable = (outside & stable_rgb & stable_depth).float()
    same = ((F.smooth_l1_loss(a, b, reduction="none")*stable).sum()/stable.sum().clamp_min(1.))
    changed = (F.relu(1.+b-a)*mask).sum()/mask.sum().clamp_min(1.)
    return FOREGROUND_WEIGHT*changed+BACKGROUND_WEIGHT*same


def data_for_mounted(root, corpus):
    registered, result = read(root / "protocol.json"), read(root / "summary.json")
    if (registered["schema"] != "mounted-paired-unseen-stop-v1" or
            registered["catalog_sha256"] != corpus["provenance"]["catalog_sha256"] or
            {j["tree"] for j in registered["jobs"]} - set(corpus["excluded_trees"])):
        raise ValueError("Mounted cohort is not reserved by the training split")
    seen = {t for fold in ("train", "validation") for row in corpus["scenes"][fold] for t in row["labelled_trees"]}
    data = []
    for job in registered["jobs"]:
        row = result["records"][job["id"]]
        if "mask" not in row:
            continue
        for path, sha in [(row[v]["file"], row[v]["sha256"]) for v in ("native", "empty")]+[(row["mask"], row["mask_sha256"])]:
            if file_hash(root / path) != sha:
                raise ValueError(f"A registered mounted image changed: {path}")
        with np.load(root / row["native"]["file"], allow_pickle=False) as native, np.load(root / row["empty"]["file"], allow_pickle=False) as empty, np.load(root / row["mask"], allow_pickle=False) as mask:
            selection = mask["instances"][::2, ::2]
            x = np.stack([image_tensor(frame["rgb"], frame["depth_m"]) for frame in (native, empty)])
            data.append((x, selection > 0, selection == mask["target_ordinal"].item(),
                         dict(id=job["id"], tree=job["tree"], seen_neighbours=sorted(seen & set(row["labelled_trees"])))))
    if not data:
        raise ValueError("No complete registered mounted pairs")
    return data, len(registered["jobs"]), result["cases"]


@torch.no_grad()
def mounted_metrics(model, device, data, threshold):
    results = []
    for lo in range(0, len(data), 12):
        rows = data[lo:lo+12]
        x = torch.from_numpy(np.concatenate([row[0] for row in rows], axis=0)).to(device=device, dtype=torch.float32)
        predictions = (model(x).sigmoid()[:, 0] >= threshold).cpu().numpy().reshape(len(rows), 2, 120, 160)
        for (pred, blank), (_, labels, target, row) in zip(predictions, rows, strict=True):
            results.append(dict(row, tp=int(np.count_nonzero(pred & labels)),
                                fp=int(np.count_nonzero(pred & ~labels)+np.count_nonzero(blank)),
                                fn=int(np.count_nonzero(~pred & labels)), empty_positive=bool(blank.sum() >= 12),
                                target_visible=bool(target.sum() >= 12), target_hit=bool(target.sum() >= 12 and (pred & target).sum() >= .25*target.sum())))
    return results


def measure(rows):
    tp, fp, fn = (sum(r[key] for r in rows) for key in ("tp", "fp", "fn"))
    return dict(views=len(rows), trees=len({r["tree"] for r in rows}), paired_iou=tp/max(1, tp+fp+fn),
                empty_positive=sum(r["empty_positive"] for r in rows), target_visible=sum(r["target_visible"] for r in rows),
                target_hit=sum(r["target_hit"] for r in rows))


def paired_delta(runs, control, treatment, strict=False, samples=1000):
    trees = sorted({r["tree"] for r in runs[0]["records"] if not strict or not r["seen_neighbours"]})
    if not trees:
        return None
    matrix = {mode: [] for mode in (control, treatment)}
    for run in runs:
        mode = run["mode"]
        if mode not in matrix:
            continue
        fields = np.zeros((len(trees), 3), dtype=np.int64)
        lookup = {tree: i for i, tree in enumerate(trees)}
        for row in run["records"]:
            if not strict or not row["seen_neighbours"]:
                fields[lookup[row["tree"]]] += [row[key] for key in ("tp", "fp", "fn")]
        matrix[mode].append(fields)
    chooser = np.random.default_rng(31651)
    draws = chooser.integers(len(trees), size=(samples, len(trees)))

    def iou(fields):
        counts = np.stack(fields)
        total = counts[:, draws].sum(axis=2)
        numerator = total[..., 0]
        return (numerator/np.maximum(1, total.sum(axis=-1))).mean(axis=0)

    differences = iou(matrix[treatment])-iou(matrix[control])
    return dict(control=control, treatment=treatment, trees=len(trees), draws=samples,
                estimated_interval=[float(x) for x in np.quantile(differences, [.025, .975])],
                scope="Paired tree bootstrap of mean-over-seeds IoU differences, conditional on the rendered holdout")


def train(args):
    groups, corpus = load_data(args.pairs.resolve(), [args.exclude])
    data, planned, cases = data_for_mounted(args.mounted, corpus)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "corpus.json", corpus)
    save(args.output / "protocol.json", dict(mode=MODES, epochs=args.epochs, batch=args.batch, seeds=args.seed,
         lead=args.lead, foreground_weight=FOREGROUND_WEIGHT, background_weight=BACKGROUND_WEIGHT,
         mounted_protocol_sha256=file_hash(args.mounted / "protocol.json"), mounted_summary_sha256=file_hash(args.mounted / "summary.json"),
         corpus_sha256=file_hash(args.output / "corpus.json"), heldout_view_plan=planned, cases=cases,
         checkpoint_rule="Train budget fixed; segmentation threshold selected on original validation only"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, removed, masks = groups["train"]
    runs = []
    for seed in args.seed:
        for mode in MODES:
            torch.manual_seed(seed)
            model = ViewNet().to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
            aug = torch.Generator(device=device).manual_seed(seed+1)
            subset = torch.Generator().manual_seed(seed+2)
            losses = []
            for epoch in range(args.epochs):
                epoch_losses = []
                index = torch.randperm(len(images), generator=subset)
                scrambled = index.roll(1+(args.lead+epoch) % (len(index)-1))
                neg = scrambled if mode == "shuffled" else index
                model.train()
                for a, b in zip(index.split(args.batch), neg.split(args.batch), strict=True):
                    xx = torch.cat([images[a], removed[b]], dim=1).to(device=device, dtype=torch.float32)
                    yy = masks[a].to(device=device, dtype=torch.float32)
                    transformed, yy = shifted(xx, yy, aug, .62)
                    gain = .83+.34*torch.rand((len(a), 3, 1, 1), generator=aug, device=device)
                    p, n = transformed.chunk(2, dim=1)
                    x = torch.cat([torch.cat([(v[:, :3]*gain).clamp(0., 1.), v[:, 3:]], dim=1) for v in (p, n)])
                    optimizer.zero_grad(set_to_none=True)
                    logit = model(x)
                    loss = objective(logit, torch.cat([yy, torch.zeros_like(yy)]))
                    if mode == "intervention":
                        loss = loss+intervention_loss(logit, p, n, yy)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite paired view fit")
                    loss.backward()
                    optimizer.step()
                    epoch_losses.append(float(loss.detach()))
                losses.append(float(np.mean(epoch_losses)))
            model.eval()
            validation = assess(model, groups["validation"], device, True, .62, THRESHOLDS)
            threshold = max(THRESHOLDS, key=lambda value: validation[value]["iou"])
            checkpoint = args.output / f"{mode}_{seed}.pt"
            torch.save(model.cpu().state_dict(), checkpoint)
            records = mounted_metrics(model.to(device), device, data, threshold)
            row = dict(mode=mode, seed=seed, device=str(device), threshold=threshold, checkpoint=checkpoint.name,
                       checkpoint_sha256=file_hash(checkpoint), losses=losses, validation=validation, records=records,
                       mounted=measure(records), no_seen_neighbour_views=measure([r for r in records if not r["seen_neighbours"]]))
            runs.append(row)
            save(args.output / f"{mode}_{seed}.json", row)
            print(json.dumps({k: row[k] for k in ("mode", "seed", "mounted", "no_seen_neighbour_views")}), flush=True)
    comparisons = [paired_delta(runs, a, b, strict) for strict in (False, True)
                   for a, b in (("shuffled", "matched"), ("matched", "intervention"), ("shuffled", "intervention"))]
    save(args.output / "summary.json", dict(runs=[{k: v for k, v in r.items() if k != "records"} for r in runs],
         paired_tree_bootstraps=comparisons, scheduled_views=planned, complete_views=len(data), cases=cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pairs", "exclude", "mounted", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--lead", type=int, default=43)
    parser.add_argument("--seed", type=int, nargs="+", default=[8203, 8204, 8205])
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch <= 0 or len(set(args.seed)) != len(args.seed) or min(args.seed) < 0:
        parser.error("Use a positive fixed training budget and distinct seeds")
    torch.set_num_threads(2)
    train(args)


if __name__ == "__main__":
    main()
