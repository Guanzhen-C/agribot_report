"""Train an RGB-D fruit detector with matched no-fruit Gazebo observations."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import label as components

from .catalog import file_hash
from .joint_stations import read, save


VARIANTS = {"rgb_standard": (False, False), "rgbd_standard": (True, False), "rgbd_counterfactual": (True, True)}
FOLDS = ("train", "validation", "test_unseen_tree")
THRESHOLDS = (.35, .50, .65)


def image_tensor(rgb, depth):
    if rgb.shape[:2] != depth.shape or rgb.ndim != 3 or rgb.shape[2] != 3 or depth.shape != (240, 320):
        raise ValueError("Expected matched 320x240 RGB and metric depth")
    rgb = np.moveaxis(rgb[::2, ::2], -1, 0).astype(np.float16)/255.
    dist = depth[::2, ::2]
    valid = np.isfinite(dist) & (dist > .02) & (dist <= 3.)
    return np.concatenate([rgb, np.where(valid, dist/3., 0.)[None], valid[None]]).astype(np.float16)


def load_data(root, exclude):
    raw = read(root / "protocol.json")
    if raw["method"] != "counterfactual-native-fruit-render-mask-v1":
        raise ValueError("Use the registered paired orchard corpus")
    catalog, original = Path(raw["catalog"]), Path(raw["survey"])
    if (file_hash(catalog), file_hash(original / "survey.json")) != (raw["catalog_sha256"], raw["survey_sha256"]):
        raise ValueError("Registered image inventory changed")
    catalogue = read(catalog)
    tree_fold = {item["tree"]: item["split"] for item in catalogue["sites"]}
    survey = read(original / "survey.json")
    folders = root / "pairs"
    excluded, known = set(), {}
    for path in exclude:
        other = read(path)
        if other["catalog_sha256"] != raw["catalog_sha256"]:
            raise ValueError("Excluded trees come from different geometry")
        excluded.update(row["tree"] for row in other["jobs"])
        known[str(path.resolve())] = file_hash(path)
    arrays = {fold: [[], [], []] for fold in FOLDS}
    record, removed = {fold: [] for fold in FOLDS}, Counter()
    for item in catalogue["sites"]:
        site, fold, tree = item["site"], item["split"], item["tree"]
        entry = folders / f"{site}.json"
        if not entry.is_file():
            removed["uncollected"] += 1
            continue
        row = read(entry)
        if "error" in row:
            removed["capture_failed"] += 1
            continue
        trees = {r["tree"] for r in row["visible"]} | {tree}
        if excluded & trees:
            removed["reserved_live_tree"] += 1
            continue
        if any(tree_fold[t] != fold for t in trees):
            removed["mixed_labelled_tree_folds"] += 1
            continue
        positive = original / survey["sites"][site]["file"]
        negative = folders / row["archive"]
        if file_hash(positive) != row["source_sha256"] or file_hash(negative) != row["archive_sha256"]:
            raise ValueError(f"Image file changed: {site}")
        with np.load(positive, allow_pickle=False) as frame, np.load(negative, allow_pickle=False) as blank:
            if (row["site"], row["tree"], frame["site"].item()) != (site, tree, site):
                raise ValueError("Image and geometry labels do not share their target ID")
            arrays[fold][0].append(image_tensor(frame["rgb"], frame["depth_m"]))
            arrays[fold][1].append(image_tensor(blank["negative_rgb"], blank["negative_depth_m"]))
            arrays[fold][2].append((blank["instances"][::2, ::2] > 0)[None])
        record[fold].append(dict(site=site, labelled_trees=sorted(trees), source_sha256=row["source_sha256"],
                                 mask_and_negative_sha256=row["archive_sha256"]))
    if not all(record.values()):
        raise ValueError("A tree-disjoint fit/evaluation fold has no complete observations")
    groups = {name: tuple(torch.from_numpy(np.stack(tensor)) for tensor in parts) for name, parts in arrays.items()}
    return groups, dict(provenance=raw, scenes=record, filtered=dict(removed), excluded_protocols=known,
                        excluded_trees=sorted(excluded))


def block(source, width):
    return nn.Sequential(nn.Conv2d(source, width, 3, padding=1), nn.GroupNorm(4, width), nn.SiLU(),
                         nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(4, width), nn.SiLU())


class ViewNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.shallow = block(5, 12)
        self.medium = block(12, 24)
        self.deep = block(24, 32)
        self.decode_medium = block(32+24, 24)
        self.decode_shallow = block(24+12, 12)
        self.head = nn.Conv2d(12, 1, 1)

    def forward(self, x):
        outer = self.shallow(x)
        half = self.medium(F.avg_pool2d(outer, 2))
        inner = self.deep(F.avg_pool2d(half, 2))
        expanded = F.interpolate(inner, size=half.shape[-2:], mode="bilinear", align_corners=False)
        medium = self.decode_medium(torch.cat([half, expanded], dim=1))
        expanded = F.interpolate(medium, size=outer.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(self.decode_shallow(torch.cat([outer, expanded], dim=1)))


def shifted(x, mask, generator, magnitude):
    count = len(x)
    move = torch.zeros((count, 2, 3), device=x.device, dtype=torch.float32)
    coin = torch.rand((count,), generator=generator, device=x.device)
    move[:, 0, 0] = torch.where(coin > .5, 1., -1.)
    move[:, 1, 1] = 1.
    move[:, :, 2] = (2.*torch.rand((count, 2), generator=generator, device=x.device)-1.)*magnitude
    coordinates = F.affine_grid(move, x.shape, align_corners=False)
    return F.grid_sample(x, coordinates, align_corners=False), F.grid_sample(mask, coordinates, mode="nearest", align_corners=False)


def objective(logits, labels):
    axes = (1, 2, 3)
    # Keep the small mask visible to the loss without selecting only large central fruit.
    fraction = labels.mean(dim=axes, keepdim=True)
    weight = torch.where(labels > 0, (1./fraction.clamp_min(.02)).sqrt().clamp_max(8.), 1.)
    masked_bce = (weight*F.binary_cross_entropy_with_logits(logits, labels, reduction="none")).mean()
    probability = logits.sigmoid()
    dice = (2.*(probability*labels).sum(dim=axes)+1.)/(probability.sum(dim=axes)+labels.sum(dim=axes)+1.)
    active = fraction.flatten() > 0
    return masked_bce+.5*((1.-dice[active]).mean() if active.any() else dice.sum()*0.)


@torch.no_grad()
def assess(model, dataset, device, depth, magnitude, threshold, limit=24):
    images, removed, labels = dataset
    prng = torch.Generator(device=device).manual_seed(2716)
    tables = {t: dict(tp=0, fp=0, fn=0, empty_images=0, empty_positive=0, target_frames=0, found_frames=0) for t in threshold}
    for offset in range(0, len(images), limit):
        sl = slice(offset, offset+limit)
        x = torch.cat([images[sl], removed[sl]], dim=0).to(device=device, dtype=torch.float32)
        y = torch.cat([labels[sl], torch.zeros_like(labels[sl])], dim=0).to(device=device, dtype=torch.float32)
        if magnitude:
            x, y = shifted(x, y, prng, magnitude)
        if not depth:
            x[:, 3:] = 0.
        prediction = model(x).sigmoid()
        y = y.bool()
        count = len(labels[sl])
        for t in threshold:
            record = tables[t]
            hit = prediction >= t
            record["tp"] += int((hit & y).sum())
            record["fp"] += int((hit & ~y).sum())
            record["fn"] += int((~hit & y).sum())
            record["empty_images"] += count
            record["empty_positive"] += int((hit[count:].flatten(1).sum(dim=1) >= 12).sum())
            actual = y[:count].flatten(1).sum(dim=1)
            overlap = (hit[:count] & y[:count]).flatten(1).sum(dim=1)
            record["target_frames"] += int((actual >= 12).sum())
            record["found_frames"] += int(((actual >= 12) & (overlap >= .25*actual)).sum())
    for row in tables.values():
        row["iou"] = row["tp"]/max(1, row["tp"]+row["fp"]+row["fn"])
    return tables


def fit(args):
    groups, corpus = load_data(args.pairs.resolve(), args.exclude)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "corpus.json", corpus)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    images, removed, mask = groups["train"]
    stats = {}
    for variant, (depth, counterfactual) in VARIANTS.items():
        torch.manual_seed(args.seed)
        model = ViewNet().to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
        augment = torch.Generator(device=device).manual_seed(args.seed+1)
        order = torch.Generator().manual_seed(args.seed+2)
        losses = []
        for epoch in range(args.epochs):
            epoch_losses = []
            model.train()
            for sample in torch.randperm(len(images), generator=order).split(args.batch):
                xx = torch.cat([images[sample], removed[sample] if counterfactual else images[sample]]).to(device=device, dtype=torch.float32)
                yy = torch.cat([mask[sample], torch.zeros_like(mask[sample]) if counterfactual else mask[sample]]).to(device=device, dtype=torch.float32)
                xx, yy = shifted(xx, yy, augment, .62)
                gain = .83+.34*torch.rand((len(xx), 3, 1, 1), generator=augment, device=device)
                xx[:, :3].mul_(gain).clamp_(0., 1.)
                if not depth:
                    xx[:, 3:] = 0.
                optimizer.zero_grad(set_to_none=True)
                loss = objective(model(xx), yy)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite vision fit: {variant}")
                loss.backward()
                optimizer.step()
                epoch_losses.append(float(loss.detach()))
            losses.append(float(np.mean(epoch_losses)))
            print(json.dumps(dict(variant=variant, epoch=epoch+1, loss=losses[-1])), flush=True)
        model.eval()
        validation = assess(model, groups["validation"], device, depth, .62, THRESHOLDS)
        chosen = max(THRESHOLDS, key=lambda t: validation[t]["iou"])
        weights = args.output / f"{variant}.pt"
        torch.save(model.cpu().state_dict(), weights)
        model.to(device)
        stats[variant] = dict(file=weights.name, sha256=file_hash(weights), threshold=chosen, depth=depth,
                              counterfactual_negatives=counterfactual, losses=losses, validation=validation,
                              test_original=assess(model, groups["test_unseen_tree"], device, depth, 0., [chosen])[chosen],
                              test_shifted=assess(model, groups["test_unseen_tree"], device, depth, .62, [chosen])[chosen])
    save(args.output / "fit.json", dict(seed=args.seed, epochs=args.epochs, batch_size=args.batch, device=str(device),
         groups={fold: len(parts[0]) for fold, parts in groups.items()}, corpus_sha256=file_hash(args.output / "corpus.json"),
         variants=stats, scope="Native simulated mask agreement and matched no-fruit false positives; no grasp actuation"))


@torch.no_grad()
def replay(args):
    fit_info = read(args.fit / "fit.json")
    model = ViewNet()
    traces = []
    for run in args.run:
        file = run.resolve()
        with np.load(file, allow_pickle=False) as data:
            x = torch.from_numpy(image_tensor(data["rgb"], data["depth_m"])[None]).float()
            cue = np.array(data["target_pixel"], dtype=float)
        row = dict(frame=str(file), frame_sha256=file_hash(file), cue=cue.tolist(), variants={})
        for name, settings in fit_info["variants"].items():
            weights = args.fit / settings["file"]
            if file_hash(weights) != settings["sha256"]:
                raise ValueError("Saved frame-based detector changed")
            model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            model.eval()
            features = x.clone()
            if not settings["depth"]:
                features[:, 3:] = 0.
            probability = model(features).sigmoid()[0, 0].numpy()
            groups, count = components(probability >= settings["threshold"])
            centres = []
            for group in range(1, count+1):
                yy, xx = np.nonzero(groups == group)
                if len(xx) >= 12:
                    p = probability[yy, xx]
                    centres.append([2.*float(np.average(xx, weights=p)), 2.*float(np.average(yy, weights=p))])
            delta = min((float(np.linalg.norm(cue-p)) for p in centres), default=None)
            row["variants"][name] = dict(components=len(centres), centroids=centres, nearest_cue_distance_px=delta)
        traces.append(row)
    save(args.output, dict(fit_sha256=file_hash(args.fit / "fit.json"), outputs=traces,
                           scope="Oracle cue used only for retrospective comparison, not inference"))
    print(json.dumps(traces, ensure_ascii=False), flush=True)


@torch.no_grad()
def examples(args):
    fit_info, corpus = read(args.fit / "fit.json"), read(args.fit / "corpus.json")
    if file_hash(args.fit / "corpus.json") != fit_info["corpus_sha256"]:
        raise ValueError("Saved detector split changed")
    settings = fit_info["variants"]["rgbd_counterfactual"]
    weights = args.fit / settings["file"]
    if file_hash(weights) != settings["sha256"]:
        raise ValueError("Saved detector checkpoint changed")
    model = ViewNet().eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    source = Path(corpus["provenance"]["survey"])
    survey = read(source / "survey.json")
    cohort = sorted(corpus["scenes"]["test_unseen_tree"], key=lambda r: sha256(r["site"].encode()).digest())[:3]
    canvas = Image.new("RGB", (320*5, 26+260*len(cohort)), "#f4f4f4")
    draw = ImageDraw.Draw(canvas)
    for i, label in enumerate(("Native orchard RGB", "Same camera, fruit removed", "Depth-difference label",
                               "Model mask on native RGB-D", "Model mask on empty RGB-D")):
        draw.text((320*i+6, 7), label, fill="#20262a")
    for i, row in enumerate(cohort):
        site = row["site"]
        positive, negative = source / survey["sites"][site]["file"], args.pairs / "pairs" / f"{site}.npz"
        if (file_hash(positive), file_hash(negative)) != (row["source_sha256"], row["mask_and_negative_sha256"]):
            raise ValueError(f"Example source changed: {site}")
        with np.load(positive, allow_pickle=False) as frame, np.load(negative, allow_pickle=False) as blank:
            first, last = frame["rgb"], blank["negative_rgb"]
            x = np.stack((image_tensor(first, frame["depth_m"]), image_tensor(last, blank["negative_depth_m"])))
            prediction = model(torch.from_numpy(x).float()).sigmoid() >= settings["threshold"]
            masks = [Image.fromarray((m.numpy()*255).astype(np.uint8)).resize((320, 240), Image.Resampling.NEAREST)
                     for m in prediction[:, 0]]
            cells = [Image.fromarray(first), Image.fromarray(last),
                     Image.fromarray(((blank["instances"] > 0)*255).astype(np.uint8)), *masks]
        y = 26+260*i
        for j, cell in enumerate(cells):
            canvas.paste(cell, (320*j, y))
        draw.text((6, y+243), f"{site} | deterministic unseen-tree test sample", fill="#20262a")
    with args.output.open("xb") as output:
        canvas.save(output, format="PNG")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="mode", required=True)
    train = actions.add_parser("fit")
    train.add_argument("--pairs", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--exclude", type=Path, action="append", default=[])
    train.add_argument("--epochs", type=int, default=8)
    train.add_argument("--batch", type=int, default=12)
    train.add_argument("--seed", type=int, default=805)
    validate = actions.add_parser("replay")
    validate.add_argument("--fit", type=Path, required=True)
    validate.add_argument("--output", type=Path, required=True)
    validate.add_argument("--run", type=Path, action="append", required=True)
    illustrate = actions.add_parser("examples")
    for name in ("fit", "pairs", "output"):
        illustrate.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode == "fit":
        if args.epochs < 1 or args.batch < 1 or args.seed < 0:
            parser.error("Invalid training budget")
        fit(args)
    elif args.mode == "replay":
        replay(args)
    else:
        examples(args)


if __name__ == "__main__":
    main()
