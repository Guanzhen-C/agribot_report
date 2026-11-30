"""Compare matched native flow and executed-prefix loss on audited original motions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .continuous_chunk import EXECUTE_STEPS, HORIZON, SCHEMA
from .continuous_dataset import sha256
from .continuous_prefix_objective import HOLD_DISTANCE_M, HOLD_WEIGHT, PREFIX_WEIGHT, loss_with_prefix
from .continuous_smolvla import ContinuousSmolVLA
from .fit_continuous_smolvla import assemble, evaluate, split


METHODS = ("native_flow", "prefix_flow")
SEED = 793


def schedule(records, step_count, batch_size, seed=SEED):
    """Balance motion with genuine near-stationary anchors, with identical draws for both models."""
    rng = np.random.default_rng(seed)
    pools = {False: [], True: []}
    for record in records:
        groups = {False: [], True: []}
        for w in record["windows"]:
            travel = float(np.linalg.norm(w.actions[:EXECUTE_STEPS, :3], axis=1).sum())
            groups[travel <= HOLD_DISTANCE_M].append((w, record["instruction"]))
        for holding, items in groups.items():
            if items:
                pools[holding].append(items)
    if not all(pools.values()):
        raise ValueError("Record both true motion and stationary observations for the Cartesian actor")
    for step in range(step_count):
        selected = []
        for j in range(batch_size):
            groups = pools[bool((step * batch_size + j) % 2)]
            group = groups[rng.integers(len(groups))]
            selected.append(group[rng.integers(len(group))])
        yield selected


def fit(args):
    records, inputs = split(args.manifest, HORIZON)
    raw = json.loads(args.manifest.read_text())
    nominated = raw["prospective_test_trees"]
    used = {r["tree"] for group in records.values() for r in group}
    if not nominated or used.intersection(nominated) or len(set(nominated)) != len(nominated):
        raise ValueError("The upcoming test trees must be distinct from training and validation")
    source_dir = Path(__file__).resolve().parent
    for name in ("continuous_chunk.py", "continuous_dataset.py", "continuous_prefix_objective.py", "continuous_smolvla.py",
                 "fit_continuous_smolvla.py", "train_continuous_prefix_pair.py"):
        source = source_dir/name
        inputs[str(source)] = sha256(source)
    args.output.mkdir(parents=True, exist_ok=False)
    results = {}
    training = records["train"]
    for method in METHODS:
        torch.manual_seed(SEED)
        model = ContinuousSmolVLA(args.device, HORIZON)
        optimizer = torch.optim.AdamW(model.actor.weights.values(), lr=args.learning_rate)
        trajectory = []
        base = evaluate(model, records["validation"], args.batch_size)
        losses = []
        for step, selected in enumerate(schedule(training, args.steps, args.batch_size), start=1):
            model.policy.train()
            optimizer.zero_grad(set_to_none=True)
            batch = assemble(selected)
            if method == "native_flow":
                loss = model.train_loss(*batch)
            else:
                loss, _ = loss_with_prefix(model, *batch)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite optimization loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.actor.weights.values(), 5., error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
            if step % 64 == 0 or step == args.steps:
                row = dict(step=step, mean_loss=float(np.mean(losses)))
                trajectory.append(row)
                print(json.dumps({"objective": method, **row}), flush=True)
                losses.clear()
        validation = evaluate(model, records["validation"], args.batch_size)
        output = args.output / f"{method}.safetensors"
        model.checkpoint(output)
        results[method] = dict(base=base, validation=validation, fixed_optimizer_steps=args.steps, history=trajectory,
                               weights=str(output), weights_sha256=sha256(output))
        print(json.dumps({"objective": method, "validation": validation}, allow_nan=False), flush=True)
        del optimizer, model, loss
        if args.device == "cuda":
            torch.cuda.empty_cache()
    if any(sha256(Path(name)) != expected for name, expected in inputs.items()):
        raise RuntimeError("A frozen input changed during the matched objective experiment")
    manifest = dict(schema=SCHEMA, horizon=HORIZON, inputs=inputs, seed=SEED, train_steps=args.steps,
                    prospective_test_trees=nominated, operations=dict(prefix_weight=PREFIX_WEIGHT, hold_weight=HOLD_WEIGHT,
                      hold_threshold_m=HOLD_DISTANCE_M, exact_prefix_steps=EXECUTE_STEPS),
                    datasets={k: [dict(site=r["site"], tree=r["tree"], **r["stats"]) for r in group]
                              for k, group in records.items()}, results=results,
                    scope="Matched offline experiment at fixed optimizer budget; no accuracy or closed-loop acceptance claim")
    (args.output / "comparison.json").write_text(json.dumps(manifest, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "output"):
        parser.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1.e-4)
    args = parser.parse_args()
    if min(args.steps, args.batch_size) < 1 or not 0. < args.learning_rate <= .01:
        parser.error("Expected positive training settings and a learning rate <= .01")
    torch.set_num_threads(2)
    fit(args)
