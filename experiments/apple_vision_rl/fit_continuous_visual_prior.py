"""Fit and test a learned flow initializer on physically verified orchard demonstrations."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from .continuous_chunk import EXECUTE_STEPS
from .continuous_dataset import sha256
from .continuous_joint_actor import JointStateSmolVLA
from .continuous_joint_observation import TCP_AND_JOINTS, JointLayout, contract, index_frames
from .continuous_visual_prior import NOISE_SCALE, PRIOR_SCHEMA, PriorSmolVLA
from .fit_continuous_custody_mix import audited_case
from .fit_continuous_joint_state import assemble
from .fit_continuous_launch_balance import PROMPT
from .retimed_continuous_study import read, verify, write


SCHEDULE = ("launch", "approach", "close", "twist", "carry", "open", "return", "approach", "launch", "carry")
SEED = 38729


def source(path, inventory):
    case, pins = audited_case(path, inventory)
    proof = read(path.parent / "physical_pick.json")
    tape = path.parent / "continuous" / case["site"] / "samples.jsonl"
    frames = index_frames(tape)
    stamp = int(proof["grip"]["sim_s"] * 1.e9)
    match = min(frames, key=lambda k: abs(k - stamp))
    if abs(stamp - match) > 100_000_000:
        raise ValueError("No measured pose adjacent to the real opposed-contact event")
    goal = np.asarray(frames[match]["measured"][:3], dtype=np.float32)
    approach = sorted(case["groups"]["approach"], key=lambda w: w.stamp_ns)
    first = approach[0].stamp_ns
    case["groups"]["launch"] = [w for w in approach if w.stamp_ns <= first + 1_800_000_000]
    return case | dict(goal=goal), pins


def sample(cases, steps, batch_size):
    pools = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for case in cases:
        side = bool(case["goal"][1] >= 0.)
        for stage, group in case["groups"].items():
            pools[stage][side][case["tree"]].extend((w, case["goal"], stage) for w in group)
    if set(pools["launch"]) != {False, True}:
        raise ValueError("The start must include successful reaches to both sides of the vehicle")
    rng = np.random.default_rng(SEED)
    for step in range(steps):
        rows = []
        for i in range(batch_size):
            stage = SCHEDULE[(step + i * 3) % len(SCHEDULE)]
            sides = sorted(pools[stage])
            trees = pools[stage][sides[(step // len(SCHEDULE) + i) % len(sides)]]
            options = trees[rng.choice(sorted(trees))]
            rows.append(options[rng.integers(len(options))])
        yield rows


def fit_batch(rows):
    images, joints, prompt, labels = assemble([(w, PROMPT) for w, _, _ in rows])
    return images, joints, prompt, labels, [g for _, g, _ in rows], [s in ("launch", "approach", "close") for _, _, s in rows]


def scores(model, cases):
    result = {}
    for case in cases:
        stages = {}
        for stage, group in case["groups"].items():
            window = [group[i] for i in np.linspace(0, len(group) - 1, min(len(group), 16), dtype=int)]
            errors, direction, rotation, jaws = [], [], [], []
            for i in range(0, len(window), 4):
                x, s, text, target = assemble([(w, PROMPT) for w in window[i:i + 4]])
                predicted = model.predict(x, s, text, generator=torch.Generator().manual_seed(SEED + i))
                a, b = (p[:, :EXECUTE_STEPS, :3].sum(axis=1) for p in (predicted, target))
                errors.extend(np.linalg.norm(a - b, axis=1) * 1000.)
                direction.extend(np.sum(a * b, axis=1) > 0.)
                rotation.extend(np.linalg.norm((predicted - target)[:, :EXECUTE_STEPS, 3:6].sum(axis=1), axis=1) * 1000.)
                jaws.extend(np.abs(predicted[:, :EXECUTE_STEPS, 6] - target[:, :EXECUTE_STEPS, 6]).mean(axis=1) * 1000.)
            stages[stage] = dict(n=len(window), endpoint_mm=float(np.mean(errors)), directed=int(np.sum(direction)),
                                 rotation_mrad=float(np.mean(rotation)), gap_mm=float(np.mean(jaws)))
        result[case["site"]] = stages
    return result


def run(args):
    protocol = read(args.protocol)
    layout = JointLayout.from_document(protocol["layout"])
    old = read(args.fit)["results"][TCP_AND_JOINTS]
    inventory = {r["site"]: r["tree"] for r in read(args.inventory)["rows"]}
    pins = {old["weights"]: old["weights_sha256"], **{str(p): sha256(p) for p in
            (args.protocol, args.fit, args.inventory, Path(__file__).resolve(),
             Path(__file__).resolve().with_name("continuous_visual_prior.py"))}}
    held, reserved = set(protocol["held_trees"]), set(protocol["route_validation_trees"]) | {114}
    training, testing = [], []
    for paths, group in ((sorted({*map(Path, protocol["train_picks"]), *args.add}), training),
                         (map(Path, protocol["held_picks"]), testing)):
        for path in paths:
            case, evidence = source(path, inventory)
            if (group is testing) != (case["tree"] in held) or case["tree"] in reserved:
                raise ValueError("No reserved tree may influence the fit")
            pins |= evidence
            group.append(case)
    record = lambda case: dict(site=case["site"], tree=case["tree"], contact_pos_m=case["goal"].tolist(),
                               counts={k: len(v) for k, v in case["groups"].items()})
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / "protocol.json", dict(inputs=pins, train=list(map(record, training)), test=list(map(record, testing)),
        steps=args.steps, warmup=args.warmup, batch=args.batch, noise_scale=NOISE_SCALE, seed=SEED,
        scope="Only recorded RGB, actual TCP/jaw, joints and language at deployment. Measured grips are training labels only."))
    torch.manual_seed(SEED)
    model = PriorSmolVLA(args.device, layout, TCP_AND_JOINTS)
    model.load_reference(Path(old["weights"]))
    optimizer = torch.optim.AdamW([dict(params=model.prior.parameters(), lr=4.e-4),
                                  dict(params=list(model.actor.weights.values()), lr=4.e-5)])
    losses = []
    for step, batch in enumerate(sample(training, args.steps + args.warmup, args.batch), 1):
        model.policy.train()
        optimizer.zero_grad(set_to_none=True)
        loss = model.training_loss(*fit_batch(batch), flow=step > args.warmup)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Nonfinite visual-prior objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*model.prior.parameters(), *model.actor.weights.values()], 5., error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        if step % 100 == 0 or step == args.warmup:
            print(json.dumps(dict(step=step, objective=float(np.mean(losses)), flow=step > args.warmup)), flush=True)
            losses.clear()
    del optimizer, loss
    path = args.output / "visual_prior.safetensors"
    model.checkpoint(path)
    model.restore(path)
    newer = scores(model, testing)
    del model
    if args.device == "cuda":
        torch.cuda.empty_cache()
    baseline = JointStateSmolVLA(args.device, layout, TCP_AND_JOINTS)
    baseline.restore(Path(old["weights"]))
    original = scores(baseline, testing)
    verify(pins)
    info = dict(weights=str(path), weights_sha256=sha256(path), input_contract=contract(layout, TCP_AND_JOINTS), prior=PRIOR_SCHEMA)
    write(args.output / "comparison.json", dict(results={TCP_AND_JOINTS: info}, metrics=dict(candidate=newer, baseline=original),
          pins={str(args.output / "protocol.json"): sha256(args.output / "protocol.json")},
          scope="Offline holdout pose predictions only; independent Gazebo custody remains required."))
    print(json.dumps(dict(candidate=newer, baseline=original)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "fit", "inventory", "output"):
        p.add_argument("--" + name, required=True, type=lambda v: Path(v).resolve())
    p.add_argument("--add", type=lambda v: Path(v).resolve(), action="append", default=[])
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--batch", type=int, choices=(2, 3, 4), default=4)
    p.add_argument("--steps", type=int, default=1100)
    p.add_argument("--warmup", type=int, default=500)
    torch.set_num_threads(2)
    run(p.parse_args())
