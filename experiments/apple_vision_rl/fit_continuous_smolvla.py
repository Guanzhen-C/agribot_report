"""Fine-tune the Cartesian SmolVLA action expert on independently audited picks."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_GAP_M, SCHEMA, integrate, prefix_targets
from .continuous_dataset import audit_recording, images_for, read_windows, sha256
from .continuous_smolvla import ContinuousSmolVLA


def split(path, horizon):
    spec = json.loads(path.read_text())
    inventory = Path(spec["inventory"]).resolve()
    trees = {row["site"]: row["tree"] for row in json.loads(inventory.read_text())["rows"]}
    used, inputs, report = set(), {path, inventory}, {}
    for part in ("train", "validation"):
        records, current = [], set()
        for row in spec[part]:
            folder, proof = (Path(row[key]).resolve() for key in ("episode", "proof"))
            instruction = row["instruction"].strip()
            if not instruction or row.get("vision_reviewed") is not True:
                raise ValueError("Use a language instruction grounded in the recorded images")
            site, sources = audit_recording(folder, proof)
            tree = trees[site]
            if tree in used:
                raise ValueError("A training tree cannot appear in validation")
            if any(r["folder"] == folder for r in records):
                raise ValueError("An episode cannot appear twice in the split")
            windows, stats = read_windows(folder, horizon)
            if not windows:
                raise ValueError(f"No valid Cartesian action windows at {folder}")
            records.append(dict(folder=folder, site=site, tree=tree, instruction=instruction,
                                windows=windows, stats=stats))
            current.add(tree)
            inputs.update(sources)
            inputs.update(image for window in windows for image in window.tracks)
        if not records:
            raise ValueError(f"No {part} recordings in the split")
        used.update(current)
        report[part] = records
    return report, {str(p): sha256(p) for p in sorted(inputs)}


def assemble(selected):
    windows, prompts = zip(*selected, strict=True)
    return (np.stack([images_for(w) for w in windows]), np.stack([w.measured for w in windows]),
            list(prompts), np.stack([w.actions for w in windows]))


def evaluate(model, validation, batch_size, *, bound_aperture=False, assemble_batch=assemble):
    samples = []
    for record in validation:
        windows = record["windows"]
        picks = np.linspace(0, len(windows)-1, min(len(windows), 16), dtype=int)
        samples.extend((windows[i], record["instruction"], *record.get("goal_input", ())) for i in picks)
    errors, endpoint, rejected = [], [], 0
    seed = torch.Generator().manual_seed(2026)
    for start in range(0, len(samples), batch_size):
        images, measured, prompts, expected = assemble_batch(samples[start:start+batch_size])
        predicted = model.predict(images, measured, prompts, generator=seed)
        if bound_aperture:
            predicted[..., 6] = np.clip(predicted[..., 6], 0., MAX_GAP_M)
        errors.extend(predicted - expected)
        for anchor, pred, truth in zip(measured[:, :8], predicted, expected, strict=True):
            try:
                target = prefix_targets(anchor, pred, 0, 0)
            except ValueError:
                rejected += 1
            else:
                expected_target = integrate(anchor, truth[:EXECUTE_STEPS])
                endpoint.append(float(np.linalg.norm(target[-1, :3] - expected_target[-1, :3])))
    e = np.stack(errors)
    return dict(windows=len(errors), translation_error_mm=float(np.linalg.norm(e[..., :3], axis=-1).mean()*1000),
                rotation_error_deg=float(np.rad2deg(np.linalg.norm(e[..., 3:6], axis=-1)).mean()),
                gap_error_mm=float(np.abs(e[..., 6]).mean()*1000), rejected_prefixes=rejected,
                valid_prefix_endpoint_error_mm=float(np.mean(endpoint)*1000) if endpoint else None)


def fit(args):
    dataset, inputs = split(args.manifest, args.horizon)
    args.output.mkdir(parents=True, exist_ok=False)
    model = ContinuousSmolVLA(args.device, args.horizon)
    opt = torch.optim.AdamW(model.actor.weights.values(), lr=args.learning_rate)
    rng = np.random.default_rng(37)
    train = dataset["train"]
    base = evaluate(model, dataset["validation"], args.batch_size)
    history = [dict(step=0, **base)]
    best = None
    for step in range(1, args.steps+1):
        model.policy.train()
        samples = []
        for idx in rng.integers(len(train), size=args.batch_size):
            rec = train[idx]
            win = rec["windows"][rng.integers(len(rec["windows"]))]
            samples.append((win, rec["instruction"]))
        opt.zero_grad(set_to_none=True)
        loss = model.train_loss(*assemble(samples))
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite continuous flow-matching loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.actor.weights.values(), 5., error_if_nonfinite=True)
        opt.step()
        if step == args.steps or step % args.eval_every == 0:
            row = dict(step=step, loss=loss.item(), **evaluate(model, dataset["validation"], args.batch_size))
            history.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
            key = (row["rejected_prefixes"], row["translation_error_mm"], row["rotation_error_deg"], row["gap_error_mm"])
            if best is None or key < best:
                best = key
                model.checkpoint(args.output / "continuous_smolvla.safetensors")
    if any(sha256(Path(path)) != value for path, value in inputs.items()):
        raise RuntimeError("A continuous demonstration changed during training")
    output = args.output / "continuous_smolvla.safetensors"
    (args.output / "fit.json").write_text(json.dumps(dict(
        schema=SCHEMA, horizon=args.horizon, weights_sha256=sha256(output),
        method="continuous-action flow-matching imitation; offline only; not reinforcement learning",
        datasets={k: [dict(site=r["site"], tree=r["tree"], instruction=r["instruction"], **r["stats"])
                      for r in group] for k, group in dataset.items()}, inputs=inputs, history=history),
        indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--output", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--horizon", type=int, default=HORIZON)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1.e-4)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.eval_every) < 1 or not 0. < args.learning_rate <= .01:
        parser.error("Expected positive training settings and a learning rate <= .01")
    torch.manual_seed(37)
    torch.set_num_threads(2)
    fit(args)
