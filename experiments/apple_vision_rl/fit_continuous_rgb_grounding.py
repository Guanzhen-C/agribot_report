"""Fit and score the two-camera spatial encoder on independent original trees."""

import argparse
from inspect import getfile
import json
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
import torch

from .continuous_dataset import sha256
from .continuous_rgb_grounding import CELL, GRID, RGBGrounding, SCHEMA, rgb_colour_logits


VIEWS = ("wrist", "overview")
SEED = 317026


def save(path, report):
    with path.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


def pixels_at(logits):
    pick = logits.flatten(1).argmax(dim=1)
    return (torch.stack((pick % GRID, pick // GRID), dim=1).float()+.5)*CELL


def prepare(data):
    views, targets, trees, roles = (data[k] for k in ("views", "pixels", "tree", "role"))
    if (views.dtype != np.uint8 or views.shape != (len(roles), 2, 3, 256, 256)
            or targets.shape != (len(roles), 2, 2) or trees.shape != roles.shape):
        raise ValueError("Invalid registered dual RGB corpus")
    groups = {part: set(trees[roles == part]) for part in ("train", "validation", "test")}
    if any(groups[a] & groups[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("The same original tree cannot appear across the split")
    frame, camera = np.nonzero((targets >= 0.).all(axis=-1))
    if not np.isfinite(targets).all() or (targets[frame, camera] >= 256.).any():
        raise ValueError("A supervised target is outside its camera canvas")
    return views[frame, camera], targets[frame, camera], roles[frame], trees[frame], camera, frame


def run(source, output, steps, device):
    if steps < 60:
        raise ValueError("Use at least 60 measured training updates")
    manifest = json.loads(source.read_text())
    if manifest["schema"] != "original-orchard-rgb-body-supervision-v1":
        raise ValueError("Require the registered native orchard RGB corpus")
    archive = source.parent/"frames.npz"
    inputs = manifest["inputs"] | {str(p): sha256(p) for p in (source, Path(__file__).resolve(),
        Path(getfile(RGBGrounding)).resolve())}
    if inputs.get(str(archive)) != sha256(archive) or any(sha256(Path(p)) != h for p, h in manifest["inputs"].items()):
        raise ValueError("The frozen RGB corpus changed")
    with np.load(archive, allow_pickle=False) as data:
        images, targets, roles, trees, cameras, frames = prepare(data)
    pools = {(r, i): np.flatnonzero((roles == r) & (cameras == i))
             for r in ("train", "validation", "test") for i in range(2)}
    if min(map(len, pools.values())) < 4:
        raise ValueError("Require at least four measured labels in every camera and split")
    if len(set(trees[roles == "test"])) < 12:
        raise ValueError("Require independent testing across at least twelve original orchard trees")
    output.mkdir(parents=True, exist_ok=False)
    save(output/"protocol.json", dict(schema=SCHEMA, inputs=inputs, steps=steps, seed=SEED,
         corpus=manifest["counts"], held_out_trees=manifest["withheld_trees"], selection="validation median error averaged across cameras",
         scope="Predict a visible fruit body from RGB alone; labels do not include the stem or certify pick success."))
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rng = np.random.default_rng(SEED)
    frames_on_device = torch.as_tensor(images, device=device)
    labels = torch.as_tensor(targets, device=device)
    eyes = torch.as_tensor(cameras, device=device)
    model = RGBGrounding().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0004)
    fixed = {i: np.median(targets[pools["train", i]], axis=0) for i in range(2)}

    @torch.inference_mode()
    def assess(role, detailed=False):
        statistics, rows = {}, []
        model.eval()
        for i, name in enumerate(VIEWS):
            indices = pools[role, i]
            picks, colour = [], []
            for k in range(0, len(indices), 16):
                ids = indices[k:k+16]
                x = frames_on_device[ids].float()/127.5-1.
                picks.append(pixels_at(model.map(x, eyes[ids])).cpu().numpy())
                colour.append(pixels_at(rgb_colour_logits(x, model.canvas)).cpu().numpy())
            predictions = dict(rgb_grounding=np.concatenate(picks), colour=np.concatenate(colour),
                               centre_prior=np.broadcast_to(fixed[i], targets[indices].shape))
            errors = {key: np.linalg.norm(p-targets[indices], axis=1) for key, p in predictions.items()}
            estimates = predictions["rgb_grounding"]
            distances = np.linalg.norm(targets[indices, None]-targets[indices][None], axis=2)
            distances[trees[indices, None] == trees[indices][None]] = -1.
            swap = distances.argmax(axis=1)
            pair = distances[np.arange(len(indices)), swap] >= 25.
            # A different original image must move the readout towards that image's measured target.
            favours = errors["rgb_grounding"] < np.linalg.norm(estimates[swap]-targets[indices], axis=1)
            statistics[name] = dict(n=len(indices), trees=len(set(trees[indices])),
                paired_swaps=int(pair.sum()), follows_rgb=int((pair & favours).sum()),
                methods={k: dict(median_px=float(np.median(e)), mean_px=float(np.mean(e)),
                                 within_12_px=int(np.count_nonzero(e <= 12.))) for k, e in errors.items()})
            if detailed:
                rows.extend(dict(dataset_row=int(frames[j]), camera=name, tree=int(trees[j]),
                    measured_uv=targets[j].tolist(), estimates={k: p[k0].tolist() for k, p in predictions.items()})
                    for k0, j in enumerate(indices))
        return statistics, rows

    best, selected, progress = float("inf"), None, []
    weights = output/"rgb_grounding.safetensors"
    state = None
    for step in range(1, steps+1):
        model.train()
        ids = np.concatenate([rng.choice(pools["train", i], size=8) for i in range(2)])
        img, uv = frames_on_device[ids].float()/255., labels[ids].clone()
        flip = torch.rand(len(ids), device=device) < .5
        img[flip] = img[flip].flip(-1)
        uv[flip, 0] = 255.-uv[flip, 0]
        scale = torch.empty((len(ids), 1, 1, 1), device=device).uniform_(.8, 1.3)
        gain = torch.empty((len(ids), 3, 1, 1), device=device).uniform_(.91, 1.10)
        img = (img*scale*gain).clamp(0., 1.)*2.-1.
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(img, eyes[ids], uv)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
        if step % 30 == 0 or step == steps:
            measures, _ = assess("validation")
            score = float(np.mean([v["methods"]["rgb_grounding"]["median_px"] for v in measures.values()]))
            row = dict(step=step, loss=float(loss.detach()), validation_equal_camera_px=score)
            progress.append(row)
            print(json.dumps(row), flush=True)
            if score < best:
                best, selected = score, step
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(state)
    save_file(state, str(weights), metadata={"schema": SCHEMA})
    validation, _ = assess("validation")
    test, predictions = assess("test", detailed=True)
    save(output/"results.json", dict(schema=SCHEMA, inputs=inputs | {str(weights): sha256(weights)},
         head=str(weights), head_sha256=sha256(weights), selected=selected, training=progress,
         validation=validation, test=test, predictions=predictions,
         scope="Conditional 2D body localization on visible real Gazebo RGB; not the action policy and not grasp evidence."))
    print(json.dumps(dict(selected=selected, test=test)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--output", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--steps", type=int, default=360)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    run(args.dataset, args.output, args.steps, args.device)
