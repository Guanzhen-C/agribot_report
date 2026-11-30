"""Compare native continuous flow with and without the measured RGB spatial cue."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import fit_continuous_launch_balance as study
from .continuous_dataset import sha256
from .continuous_grounded_actor import ChassisGroundedVLA, RESIDUAL_SCHEMA
from .continuous_smolvla import ContinuousSmolVLA
from .fit_continuous_smolvla import assemble
from .retimed_continuous_study import read, verify, write
from .train_continuous_prefix_pair import SEED


METHODS = ("native_matched", "chassis_rgb_grounded")


def guarded_sources(visual_fit, holdout, action_reference):
    fit, base = read(visual_fit), read(action_reference)
    protocol = read(visual_fit.parent/"protocol.json")
    expected = base["results"]["launch_balanced"]
    checkpoint, encoder = Path(expected["weights"]), Path(fit["head"])
    proof = {str(checkpoint): expected["weights_sha256"], str(encoder): fit["head_sha256"]}
    verify(proof)
    if not {r["tree"] for r in holdout} <= set(protocol["held_out_trees"]):
        raise ValueError("Every action holdout tree must also be withheld from vision training")
    view = fit["test"]["overview"]
    errors = {key: row["median_px"] for key, row in view["methods"].items()}
    if (view["trees"] < 4 or view["follows_rgb"] < 4 or
            errors["rgb_grounding"] >= min(errors["colour"], errors["centre_prior"])):
        raise ValueError("The chassis encoder has not established independent spatial grounding")
    return checkpoint, encoder, proof | {str(p): sha256(p) for p in (visual_fit, visual_fit.parent/"protocol.json",
        action_reference, Path(__file__).resolve(), Path(__file__).with_name("continuous_grounded_actor.py"),
        Path(__file__).with_name("continuous_rgb_grounding.py"))}


def run(args):
    train, tests, _, pins = study.corpus(args)
    base, visual, extra = guarded_sources(args.rgb_fit, tests, args.action_reference)
    pins |= extra
    verify(pins)
    args.output.mkdir(parents=True, exist_ok=False)
    case_map = lambda group: [dict(site=r["site"], tree=r["tree"], frames=len(r["windows"]),
        launch_frames=len(r["launch"])) for r in group]
    write(args.output/"protocol.json", dict(inputs=pins, steps=args.steps, training=case_map(train), comparison=case_map(tests),
        methods=METHODS, scope="Matched native flow updates on the same measured actions. The recurrent action benchmark "
        "is a previously frozen development cohort; not a new live claim. Vision uses only onboard RGB."))

    metrics, weights = {}, {}
    for method in METHODS:
        grounded = method == "chassis_rgb_grounded"
        model = ChassisGroundedVLA(args.device, encoder=visual) if grounded else ContinuousSmolVLA(args.device)
        if grounded:
            model.restore_action_reference(base)
            params = model.trainable()
            groups = [dict(params=list(model.actor.weights.values()), lr=8.e-5),
                      dict(params=list(model.scene_projection.parameters()), lr=6.e-4)]
        else:
            model.restore(base)
            params = list(model.actor.weights.values())
            groups = [dict(params=params, lr=8.e-5)]
            metrics["starting_model"] = study.scores(model, tests)
        optimizer = torch.optim.AdamW(groups)
        running = []
        for step, batch in enumerate(study.selected_batches(train, args.steps, emphasis=True), 1):
            torch.manual_seed(SEED + step)
            model.policy.train()
            optimizer.zero_grad(set_to_none=True)
            loss = model.train_loss(*assemble(batch))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5., error_if_nonfinite=True)
            optimizer.step()
            running.append(float(loss.detach()))
            if step % 32 == 0 or step == args.steps:
                print(json.dumps(dict(method=method, updates=step, loss=float(np.mean(running))), allow_nan=False), flush=True)
                running.clear()
        path = args.output/f"{method}.safetensors"
        model.checkpoint(path)
        model.restore(path)
        pins[str(path)] = sha256(path)
        weights[method] = dict(path=str(path), sha256=pins[str(path)], visual_residual=RESIDUAL_SCHEMA if grounded else None)
        metrics[method] = study.scores(model, tests)
        if grounded:
            model.disconnect()
        del model, groups, params, optimizer, loss
        if args.device == "cuda":
            torch.cuda.empty_cache()
    verify(pins)
    aggregate = {key: study.totals(data) for key, data in metrics.items()}
    write(args.output/"comparison.json", dict(inputs=pins, weights=weights, aggregate_launch=aggregate, by_site=metrics,
          invalid_endpoint_penalty_mm=study.INVALID_MM, scope="Offline action inference on held-out driving recordings."))
    print(json.dumps(aggregate, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    p = lambda v: Path(v).resolve()
    for option in ("manifest", "initial", "slow-route", "output", "rgb-fit", "action-reference"):
        parser.add_argument("--"+option, type=p, required=True)
    parser.add_argument("--hold", nargs=2, type=p, action="append", required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--steps", type=int, choices=range(64, 513), default=128, metavar="64..512")
    torch.set_num_threads(2)
    run(parser.parse_args())
