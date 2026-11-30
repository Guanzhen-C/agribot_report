"""Audit a frozen continuous SmolVLA adapter on untouched original orchard trees."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .continuous_chunk import EXECUTE_STEPS, integrate, prefix_targets
from .continuous_dataset import audit_recording, images_for, read_windows, sha256
from .continuous_smolvla import ContinuousSmolVLA


def compare(window, prediction, action_name):
    wanted = window.actions
    delta = prediction - wanted
    actual_end = integrate(window.measured, wanted[:EXECUTE_STEPS])[-1, :3]
    expected_dist = float(np.linalg.norm(actual_end - window.measured[:3]))
    try:
        end = prefix_targets(window.measured, prediction, window.stamp_ns, window.stamp_ns)[-1, :3]
        end_error = float(np.linalg.norm(actual_end - end) * 1000.)
    except ValueError:
        end_error = None
    return dict(t_ns=window.stamp_ns, teacher_action_at_anchor=action_name,
                xyz_step_error_mm=float(np.linalg.norm(delta[:, :3], axis=1).mean()*1000.),
                rot_step_error_deg=float(np.rad2deg(np.linalg.norm(delta[:, 3:6], axis=1)).mean()),
                gap_step_error_mm=float(np.abs(delta[:, 6]).mean()*1000.),
                prefix_endpoint_error_mm=end_error, stationary_baseline_endpoint_mm=expected_dist*1000.,
                predicted=prediction.tolist())


def summarize(rows):
    accepted = [r for r in rows if r["prefix_endpoint_error_mm"] is not None]
    return dict(
        windows=len(rows), rejected=len(rows)-len(accepted),
        xyz_step_error_mm=float(np.mean([r["xyz_step_error_mm"] for r in rows])) if rows else None,
        prefix_endpoint_error_mm=float(np.mean([r["prefix_endpoint_error_mm"] for r in accepted])) if accepted else None,
        stationary_baseline_endpoint_mm=float(np.mean([r["stationary_baseline_endpoint_mm"] for r in accepted]))
        if accepted else None,
        accepted_prefix_within_5mm=sum(r["prefix_endpoint_error_mm"] <= 5. for r in accepted),
    )


def score(args):
    fit = json.loads(args.fit.read_text())
    if sha256(args.weights) != args.sha256 or fit["weights_sha256"] != args.sha256:
        raise ValueError("Expected the adapter frozen before collecting the holdout sequence")
    site, sources = audit_recording(args.episode, args.proof)
    inventory = json.loads(args.inventory.read_text())["rows"]
    tree, = [r["tree"] for r in inventory if r["site"] == site]
    if any(r["tree"] == tree for split in fit["datasets"].values() for r in split):
        raise ValueError("The test tree was used to fit or select the adapter")
    windows, stats = read_windows(args.episode, fit["horizon"])
    if not windows:
        raise ValueError("No measured action windows from the held-out tree")
    harvest = next(path for path in sources if path.name == "harvest.json")
    phases = [(event["sim_time"] * 1.e9, event["action"]) for event in json.loads(harvest.read_text())["events"]
              if event["event"] == "task_policy_step"]
    pins = {str(p): sha256(p) for p in [*sources, args.inventory, args.fit, args.weights, Path(__file__).resolve()]}
    pins.update((str(p), sha256(p)) for w in windows for p in w.tracks)
    model = ContinuousSmolVLA(args.device, fit["horizon"])
    cases = {}
    for label in ("unadapted", "frozen_adapter"):
        if label == "frozen_adapter":
            model.restore(args.weights)
        seed = torch.Generator().manual_seed(196)
        rows = []
        for start in range(0, len(windows), args.batch_size):
            batch = windows[start:start+args.batch_size]
            estimates = model.predict(np.stack([images_for(w) for w in batch]),
                                      np.stack([w.measured for w in batch]), [args.instruction] * len(batch),
                                      generator=seed)
            for w, predicted in zip(batch, estimates, strict=True):
                phase = next((name for stamp, name in reversed(phases) if stamp <= w.stamp_ns), "START")
                rows.append(compare(w, predicted, phase))
        cases[label] = dict(summary=summarize(rows), by_phase={p: summarize([r for r in rows
                          if r["teacher_action_at_anchor"] == p]) for p in sorted({r["teacher_action_at_anchor"] for r in rows})},
                            records=rows)
        print(json.dumps({label: cases[label]["summary"]}, allow_nan=False), flush=True)
    if any(sha256(Path(p)) != sha for p, sha in pins.items()):
        raise RuntimeError("Frozen evaluator inputs changed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(dict(site=site, tree=tree, horizon=fit["horizon"], dataset=stats, instruction=args.instruction,
                       inputs=pins, results=cases,
                       scope="Offline unseen-tree accuracy; phase labels are only used after inference for grouping"),
                  stream, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "weights", "episode", "proof", "inventory", "output"):
        p.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--instruction", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--batch-size", type=int, default=4)
    args = p.parse_args()
    if args.batch_size < 1:
        p.error("batch size must be positive")
    torch.set_num_threads(2)
    score(args)
