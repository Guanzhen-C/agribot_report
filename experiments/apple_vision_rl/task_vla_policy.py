"""Fine-tune SmolVLA's native action expert on complete Lite6 harvest demonstrations."""

import argparse
import base64
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

from paper.pose_pairs import cohort_observations, flow_consistency, step_pairs
from task_vla_wire import (ANNOTATED_CAPTURE_SCHEMA, ANNOTATED_INSTRUCTION, Action, CAPTURE_SCHEMA,
                           GripFeedback, INSTRUCTIONS, RAW_STATE_DIM, RESEARCH_SCHEMA, SCHEMA, STATE_DIM,
                           STATE_DIMS, VIEW_SHAPE, VISUAL_SCHEMA, encode_feedback)
from vla_policy import BASE, BACKBONE, BASE_REVISION, BASE_SHA256, Lite6VLA, MIN_MARGIN, SEED, verdict
from vla_wire import VIEW_SCHEMA as WRIST_SCHEMA


def model_for(device, schema):
    return Lite6VLA(BASE, BACKBONE, device, state_dim=STATE_DIMS[schema], action_dim=len(Action),
                    view_shape=VIEW_SHAPE, view_schema=schema)


def read_episode(path, schema, allow_annotated=False):
    with np.load(path, allow_pickle=False) as episode:
        images, states, actions = (episode[key] for key in ("views", "state", "actions"))
        command = episode["instruction"].item()
        capture = episode["view_schema"].item()
        annotated = allow_annotated and capture == ANNOTATED_CAPTURE_SCHEMA and command == ANNOTATED_INSTRUCTION
        if not (annotated or capture == CAPTURE_SCHEMA and command in INSTRUCTIONS.values()):
            raise ValueError(f"Unrecognized demonstration schema or instruction: {path}")
    start = (Action.PREGRASP,) if annotated else (Action.SELECT_LEFT, Action.SELECT_RIGHT)
    if (actions.ndim != 1 or len(actions) == 0 or
            images.shape != (len(actions), *VIEW_SHAPE) or images.dtype != np.uint8 or
            states.shape != (len(actions), RAW_STATE_DIM) or not np.isfinite(states).all() or
            not np.issubdtype(actions.dtype, np.integer) or
            not np.all((actions >= 0) & (actions < len(Action))) or
            actions[0] not in start or actions[-1] != Action.FINISH or
            annotated and (states[0, 20] != 1. or np.isin(actions, (Action.SELECT_LEFT, Action.SELECT_RIGHT)).any())):
        raise ValueError(f"Incomplete or invalid demonstration: {path}")
    feedback, encoded = GripFeedback(), []
    for index, (state, action) in enumerate(zip(states, actions, strict=True)):
        images[index], features = encode_feedback(state, images[index], feedback, schema)
        encoded.append(features)
        feedback.completed(Action(int(action)))
    return images, np.stack(encoded), actions, [command] * len(actions)


def evaluate(model, episodes):
    reports = []
    for path, (views, state, labels, instructions) in episodes:
        steps = []
        for start in range(0, len(labels), 4):
            end = start+4
            scores = model.scores(views[start:end], state[start:end], instructions[start:end])
            for vector, wanted in zip(scores, labels[start:end], strict=True):
                predicted, margin = verdict(vector, len(Action))
                steps.append(dict(expected=Action(wanted).name, predicted=Action(predicted).name,
                                  margin=margin, passed=predicted == int(wanted) and margin >= MIN_MARGIN))
        reports.append(dict(episode=str(path), correct=sum(row["passed"] for row in steps),
                            total=len(steps), steps=steps))
    return reports


def fruit_sites(paths):
    sites = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as record:
            sites.add(record["selected_site" if "selected_site" in record else "selected"].item())
    return sites


def task_adapter_metadata(path):
    with safe_open(path, framework="pt") as checkpoint:
        metadata = checkpoint.metadata() or {}
    if metadata.get("view_schema") not in STATE_DIMS:
        raise ValueError("Not a whole-task SmolVLA adapter")
    return metadata


def task_adapter_schema(path):
    return task_adapter_metadata(path)["view_schema"]


def flow_losses(policy, batch, paired):
    images, masks = policy.prepare_images(batch)
    args = (images, masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK],
            policy.prepare_state(batch), policy.prepare_action(batch))
    net, actions = policy.model, args[-1]
    if not paired:
        loss = net(*args)[:, :, :len(Action)].mean()
        return loss, loss.new_zeros(())
    noise, time = net.sample_noise(actions.shape, actions.device), net.sample_time(len(actions), actions.device)
    noise[1] = noise[0]
    # At high noise the action cannot be recovered just by reading its partially revealed label.
    time[0] = .7+.299*time[0]
    time[1] = time[0]
    prediction = []
    hook = net.action_out_proj.register_forward_hook(lambda _, inputs, value: prediction.append(value))
    try:
        loss = net(*args, noise=noise, time=time)[:, :, :len(Action)].mean()
    finally:
        hook.remove()
    velocity, = prediction
    return loss, flow_consistency(velocity, time, len(Action))


def train(args):
    if set(map(Path.resolve, args.train)) & set(map(Path.resolve, args.holdout)):
        raise ValueError("Training and holdout episodes must be disjoint")
    train_sites, holdout_sites = fruit_sites(args.train), fruit_sites(args.holdout)
    shared = train_sites & holdout_sites
    if args.require_unseen_fruit and shared:
        raise ValueError("Held-out fruit also occurs in training: " + ", ".join(sorted(shared)))
    schema = RESEARCH_SCHEMA if args.research_feedback else VISUAL_SCHEMA if args.visual_feedback else SCHEMA
    training = [read_episode(path, schema, args.allow_annotated) for path in args.train]
    validation = [(path, read_episode(path, schema, args.allow_annotated)) for path in args.holdout]
    parking_groups, parking_comparisons, primary_validation = [], [], set()
    inputs_sha256 = None
    if args.park_cohort:
        observed = cohort_observations(args.park_cohort, args.train, args.holdout)
        parking_groups, parking_comparisons = step_pairs(list(zip(args.train, training, strict=True)), observed)
        primary_validation = {str(path) for path in args.holdout if observed.get(path.resolve(), {}).get("split") == "validation"}
        if not parking_groups or not primary_validation:
            raise ValueError("Need verified training pairs and a separate validation capture from the parked cohort")
        inputs = {path.resolve() for path in [*args.train, *args.holdout]}
        if args.init_task:
            inputs.add(args.init_task.resolve())
        if args.init_wrist:
            inputs.add(args.init_wrist.resolve())
        inputs_sha256 = {}
        for path in sorted(inputs):
            with path.open("rb") as stream:
                inputs_sha256[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    images, states, labels = (np.concatenate([episode[i] for episode in training]) for i in range(3))
    instructions = [item for episode in training for item in episode[3]]
    supports_annotated = ANNOTATED_INSTRUCTION in instructions
    indices = [np.flatnonzero(labels == ix) for ix in range(len(Action))]
    if any(len(group) == 0 for group in indices):
        missing = [a.name for a in Action if not len(indices[a])]
        raise ValueError("Missing demonstration actions: " + ", ".join(missing))
    paired_frame = np.arange(len(labels))
    begin = 0
    for _, _, episode_actions, _ in training:
        # The fixture transfer changes grip feedback, but hardly changes the image.
        detach, = begin + np.flatnonzero(episode_actions == Action.DETACH)
        retreat, = begin + np.flatnonzero(episode_actions == Action.RETREAT)
        paired_frame[detach], paired_frame[retreat] = retreat, detach
        begin += len(episode_actions)
    args.output.mkdir(parents=True, exist_ok=False)
    model = model_for(args.device, schema)
    if args.init_wrist:
        model.restore(args.init_wrist, view_schema=WRIST_SCHEMA)
    elif args.init_task:
        model.restore(args.init_task, view_schema=task_adapter_schema(args.init_task))
    rng = np.random.default_rng(SEED)
    optimizer = torch.optim.AdamW(model.weights.values(), lr=args.lr, fused=model.device.type == "cuda")
    history, matched_batches, best = [], 0, None
    started = time.monotonic()
    for step in range(1, args.steps+1):
        model.policy.train()
        target = (np.arange(args.batch_size)+(step-1)*args.batch_size) % len(Action)
        chosen = [rng.choice(indices[action]) for action in target]
        paired = bool(parking_groups) and step % 2 == 1
        if paired:
            same_fruit = parking_groups[rng.integers(len(parking_groups))]
            chosen[:2] = same_fruit[rng.integers(len(same_fruit))]
            target[:2] = labels[chosen[:2]]
            matched_batches += 1
        rgbd = images[chosen].copy()
        state = states[chosen].copy()
        for i in range(len(rgbd)):
            if target[i] in (Action.DETACH, Action.RETREAT) and rng.random() < .5:
                rgbd[i] = images[paired_frame[chosen[i]]]
            if rng.random() < .85:
                rgbd[i, 0] = np.clip(rgbd[i, 0]*rng.uniform(.72, 1.25), 0, 255)
                rgbd[i, 2] = np.clip(rgbd[i, 2]*rng.uniform(.82, 1.17), 0, 255)
            if target[i] >= Action.PREGRASP:
                for camera in (0, 2):
                    if rng.random() < .4:
                        rgbd[i, camera] = 128
            if schema in {VISUAL_SCHEMA, RESEARCH_SCHEMA} and target[i] <= Action.ADVANCE:
                if target[i] in (Action.LEFT, Action.RIGHT) and state[i, STATE_DIM+1] > .2 and rng.random() < .5:
                    rgbd[i, :2] = rgbd[i, :2, :, :, ::-1]
                    state[i, STATE_DIM] *= -1.
                    target[i] = Action.RIGHT if target[i] == Action.LEFT else Action.LEFT
                for camera in (0, 2):
                    if rng.random() < .6:
                        rgbd[i, camera] = 128
        state[:, :20] += rng.normal(0, .008, size=state[:, :20].shape)
        state[:, 21] *= rng.integers(0, 2, size=len(state))
        batch = model.batch(rgbd, state, [instructions[ix] for ix in chosen])
        batch[ACTION] = (torch.nn.functional.one_hot(torch.as_tensor(target, device=model.device), len(Action))
                         .float().unsqueeze(1)*2.-1.)
        optimizer.zero_grad(set_to_none=True)
        with model.autocast():
            vanilla, consistency = flow_losses(model.policy, batch, paired)
            loss = vanilla+args.park_consistency*consistency
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite whole-task SmolVLA adaptation loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.weights.values(), 5.)
        optimizer.step()
        if step in (1, args.steps) or step % args.eval_every == 0:
            results = evaluate(model, validation)
            passed = step >= args.min_steps and all(row["correct"] == row["total"] for row in results)
            stats = dict(step=step, loss=loss.item(), correct=sum(row["correct"] for row in results),
                         total=sum(row["total"] for row in results), elapsed_sec=time.monotonic()-started)
            selected = passed and not args.park_cohort
            if args.park_cohort:
                main = [row for row in results if row["episode"] in primary_validation]
                rank = (sum(row["correct"] == row["total"] for row in main), sum(row["correct"] for row in main),
                        sum(min(.5, s["margin"]) for row in main for s in row["steps"] if s["passed"]))
                selected = step >= args.min_steps and (best is None or rank > best["rank"])
                if selected:
                    best = dict(step=step, rank=rank, all_validation_actions_passed=passed)
                stats.update(parked_episodes_passed=rank[0], parked_episodes=len(main), parked_actions_correct=rank[1],
                             parked_actions=sum(row["total"] for row in main), paired_flow_loss=consistency.item(),
                             paired_batches=matched_batches)
            print(json.dumps(stats), flush=True)
            history.append(dict(**stats, episodes=results))
            (args.output / "adaptation.json").write_text(json.dumps(dict(
                base_revision=BASE_REVISION, view_schema=schema, action_names=[a.name for a in Action],
                method="whole-task SmolVLA action-expert imitation", min_margin=MIN_MARGIN,
                paired_detach_retreat_views=True, supports_annotated_target=supports_annotated,
                train=[str(path) for path in args.train], holdout=[str(path) for path in args.holdout],
                wrist_init=str(args.init_wrist) if args.init_wrist else None,
                task_init=str(args.init_task) if args.init_task else None,
                training_fruit=sorted(train_sites), holdout_fruit=sorted(holdout_sites),
                overlapping_fruit=sorted(shared),
                park_cohort=str(args.park_cohort.resolve()) if args.park_cohort else None,
                park_consistency=args.park_consistency, parking_comparisons=parking_comparisons,
                inputs_sha256=inputs_sha256,
                optimization=dict(steps=args.steps, min_steps=args.min_steps, batch_size=args.batch_size,
                                  eval_every=args.eval_every, learning_rate=args.lr, seed=SEED),
                primary_validation=sorted(primary_validation), selected_research_checkpoint=best,
                checkpoint_accepted=best["all_validation_actions_passed"] if best else passed,
                history=history), indent=2)+"\n")
            if selected:
                save_file({key: value.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                           for key, value in model.weights.items()}, args.output /
                          ("candidate_task.safetensors" if args.park_cohort else "lite6_task.safetensors"),
                          metadata={"base_revision": BASE_REVISION, "view_schema": schema,
                                    "supports_annotated_target": str(supports_annotated).lower()})
                if not args.park_cohort:
                    return
    if best is not None:
        return
    raise RuntimeError("Not all held-out whole-task actions passed; no whole-task adapter released")


def serve(args):
    protocol = sys.stdout

    def respond(value):
        print(json.dumps(value, allow_nan=False), file=protocol, flush=True)

    with redirect_stdout(sys.stderr):
        metadata = task_adapter_metadata(args.adapter)
        schema = metadata["view_schema"]
        annotated = metadata.get("supports_annotated_target") == "true"
        model = model_for(args.device, schema)
        model.restore(args.adapter)
    respond(dict(ready=True, policy="SmolVLA", base_revision=BASE_REVISION, base_sha256=BASE_SHA256,
                 view_schema=schema, min_margin=MIN_MARGIN, device=args.device, supports_annotated_target=annotated))
    for line in sys.stdin:
        try:
            request = json.loads(line)
            images = np.frombuffer(base64.b64decode(request["views"], validate=True), np.uint8).reshape(VIEW_SHAPE)
            state = np.asarray(request["state"], np.float32)
            if state.shape != (STATE_DIMS[schema],) or not np.isfinite(state).all():
                raise ValueError("Invalid whole-task robot feedback")
            instruction = request["instruction"]
            if instruction not in INSTRUCTIONS.values() and not (annotated and instruction == ANNOTATED_INSTRUCTION):
                raise ValueError("The instruction is not supported by this task adapter")
            start = time.monotonic()
            with redirect_stdout(sys.stderr):
                scores = model.scores(images[None], state[None], [instruction])[0]
            action, margin = verdict(scores, len(Action))
            respond(dict(action=action, margin=margin, scores=scores.tolist(),
                         latency_ms=(time.monotonic()-start)*1000))
        except Exception as error:
            respond(dict(error=str(error)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    modes = parser.add_subparsers(dest="mode", required=True)
    fit = modes.add_parser("train")
    fit.add_argument("--train", type=Path, nargs="+", required=True)
    fit.add_argument("--holdout", type=Path, nargs="+", required=True)
    init = fit.add_mutually_exclusive_group()
    init.add_argument("--init-wrist", type=Path)
    init.add_argument("--init-task", type=Path)
    fit.add_argument("--require-unseen-fruit", action="store_true")
    fit.add_argument("--allow-annotated", action="store_true", help="Use separately annotated research fruit demos")
    feedback = fit.add_mutually_exclusive_group()
    feedback.add_argument("--visual-feedback", action="store_true")
    feedback.add_argument("--research-feedback", action="store_true", help="Use measured relative posture and grip travel")
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--park-cohort", type=Path, help="Use verified same-fruit positive pairs; train for the full step budget")
    fit.add_argument("--park-consistency", type=float, default=0., help="Weight of shared-noise cross-parking consistency")
    fit.add_argument("--steps", type=int, default=1200)
    fit.add_argument("--min-steps", type=int, default=1, help="Earliest step to save a passing checkpoint")
    fit.add_argument("--batch-size", type=int, default=4)
    fit.add_argument("--eval-every", type=int, default=100)
    fit.add_argument("--lr", type=float, default=1e-4)
    worker = modes.add_parser("serve")
    worker.add_argument("--adapter", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    if args.mode == "train":
        if min(args.steps, args.batch_size, args.eval_every) < 1:
            parser.error("Training steps, batch size and evaluation interval must be positive")
        if not 1 <= args.min_steps <= args.steps:
            parser.error("--min-steps must be within the total step budget")
        if not 0. <= args.park_consistency <= 1. or (args.park_consistency and not args.park_cohort):
            parser.error("A positive --park-consistency requires --park-cohort and a weight up to 1")
        if args.park_cohort and (args.batch_size < 2 or not args.allow_annotated):
            parser.error("Paired parking requires --allow-annotated and at least two examples per batch")
        train(args)
    else:
        serve(args)


if __name__ == "__main__":
    main()
