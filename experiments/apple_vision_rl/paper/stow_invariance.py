"""Isolate a measured stow-distance shortcut in SmolVLA's native action expert."""

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import json

import numpy as np
from safetensors.torch import save_file
import torch
from lerobot.utils.constants import ACTION

from task_vla_policy import evaluate, flow_losses, model_for, read_episode, task_adapter_metadata
from task_vla_wire import Action, INSTRUCTIONS, RESEARCH_SCHEMA, STATE_DIMS, VIEW_SHAPE
from vla_policy import BASE_REVISION, MIN_MARGIN, verdict
from .catalog import file_hash
from .joint_stations import read, save


SCHEMA = "stow-counterfactual-flow-v1"
METHODS = ("unchanged", "nuisance_aug", "paired_invariance")
DISTANCES = (0., .625, 1.25, 1.875, 2.5)
PAIR_CHOICES = {INSTRUCTIONS["left"]: int(Action.SELECT_LEFT), INSTRUCTIONS["right"]: int(Action.SELECT_RIGHT)}


def archive_pair(path):
    ledger = path / "harvest.json"
    event, = [e for e in read(ledger)["events"] if e["event"] == "paper_paired_instruction_check"]
    sources = [path / event[role]["model_input"] for role in ("actual", "alternative")]
    with np.load(sources[0], allow_pickle=False) as first, np.load(sources[1], allow_pickle=False) as other:
        instructions = [str(r["instruction"].item()) for r in (first, other)]
        if (set(instructions) != set(PAIR_CHOICES) or not np.array_equal(first["views"], other["views"]) or
                not np.array_equal(first["state"], other["state"])):
            raise ValueError(f"The two commands must use exactly the same observation: {path}")
        image, state = first["views"], first["state"]
    if (image.shape != VIEW_SHAPE or image.dtype != np.uint8 or state.shape != (STATE_DIMS[RESEARCH_SCHEMA],) or
            not np.isfinite(state).all() or np.any(state[20:24] != 0.)):
        raise ValueError(f"Not a recorded unselected relative-feedback observation: {path}")
    return (image, state, instructions), [ledger, *sources]


def freeze(args):
    origin = read(args.origin)
    if origin["view_schema"] != RESEARCH_SCHEMA or task_adapter_metadata(args.adapter)["view_schema"] != RESEARCH_SCHEMA:
        raise ValueError("An existing relative-feedback adaptation and its checkpoint are required")
    train, val = [sorted({str(Path(p).resolve()) for p in origin[key]}) for key in ("train", "holdout")]
    if set(train) & set(val):
        raise ValueError("The original train and calibration archives overlap")
    paths = [args.origin, args.adapter, args.catalogue, Path(__file__), *map(Path, train+val)]
    catalogue = read(args.catalogue)
    trees = {row["site"]: row["tree"] for row in catalogue["sites"]}
    seen = {trees.get(name) for name in origin["training_fruit"]+origin["holdout_fruit"]}
    selector_archive, source_trees = [], set()
    for kind, archives in (("archival_holdout", args.archive), ("known_compact_diagnostic", args.diagnostic)):
        for archive in archives:
            archive = archive.resolve()
            manifest_file = archive / "mission.json"
            scene = read(manifest_file)["manifest"]
            tree, = {trees[name] for name in (scene["paper_target_site"], scene["paper_context_site"])}
            if tree in seen or tree in source_trees:
                raise ValueError(f"Repeated tree or overlap with training/calibration: {tree}")
            source_trees.add(tree)
            _, sources = archive_pair(archive)
            paths.extend([manifest_file, *sources])
            selector_archive.append(dict(path=str(archive), tree=tree, role=kind))
    if not selector_archive or not args.archive:
        raise ValueError("Supply sealed camera observations from a separate tree")
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = {str(p.resolve()): file_hash(p) for p in paths}
    save(args.output / "plan.json", dict(schema=SCHEMA, adapter=str(args.adapter.resolve()), train=train, calibration=val,
         source_selection=selector_archive, inputs=inputs, distances=DISTANCES, seed=args.seed, methods=METHODS,
         optimizer=dict(steps=args.steps, learning_rate=4e-5, pairs_every=2, batch_size=4, consistency=.35),
         scope="Selection-state scalar interventions, not synthetic robot poses or closed-loop harvesting"))
    print(json.dumps(dict(train_episodes=len(train), calibration_episodes=len(val), archived_trees=len(source_trees),
                          methods=len(METHODS), steps_each=args.steps)), flush=True)


def scored(model, frames, batch_size=4):
    result = []
    for start in range(0, len(frames), batch_size):
        images, states, text, labels, keys = zip(*frames[start:start+batch_size], strict=True)
        predictions = model.scores(np.stack(images), np.stack(states), list(text))
        for raw, expected, key in zip(predictions, labels, keys, strict=True):
            action, margin = verdict(raw, len(Action))
            result.append(dict(**key, expected=Action(expected).name, predicted=Action(action).name,
                               margin=margin, success=action == expected and margin >= MIN_MARGIN))
    return result


def selection_report(model, test):
    frames = []
    for meta, (image, state, instructions) in test:
        for distance in (None, *DISTANCES):
            measured = state.copy()
            if distance is not None:
                measured[-2] = distance
            for text in instructions:
                frames.append((image, measured, text, PAIR_CHOICES[text],
                               dict(tree=meta["tree"], role=meta["role"], distance=distance)))
    results, pairs = scored(model, frames), []
    for i in range(0, len(results), 2):
        actual, alternative = results[i:i+2]
        pairs.append({k: actual[k] for k in ("tree", "role", "distance")} |
                     dict(correct=actual["success"] and alternative["success"], actions=[actual, alternative]))
    return dict(pairs=pairs, counts={role: {"native_pass": sum(r["correct"] for r in pairs if r["role"] == role and r["distance"] is None),
                        "native_total": sum(r["role"] == role and r["distance"] is None for r in pairs),
                        "stress_pass": sum(r["correct"] for r in pairs if r["role"] == role and r["distance"] is not None),
                        "stress_total": sum(r["role"] == role and r["distance"] is not None for r in pairs)}
                       for role in {row["role"] for row in pairs}})


def train_variant(model, method, episodes, optimizer_args, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    images, states, labels = (np.concatenate([episode[i] for episode in episodes]) for i in range(3))
    strings = [text for e in episodes for text in e[3]]
    indices = [np.flatnonzero(labels == index) for index in range(len(Action))]
    selection = np.flatnonzero(np.isin(labels, (Action.SELECT_LEFT, Action.SELECT_RIGHT)))
    if not len(selection) or any(not len(group) for group in indices):
        raise ValueError("Train with complete demos covering every whole-task action")
    training = torch.optim.AdamW(model.weights.values(), lr=optimizer_args["learning_rate"], fused=model.device.type == "cuda")
    loss_rows, frequencies, pairs = [], Counter(), 0
    for step in range(optimizer_args["steps"]):
        size = optimizer_args["batch_size"]
        sampled = (step*size+np.arange(size)) % len(Action)
        rows = np.array([rng.choice(indices[a]) for a in sampled])
        paired = step % optimizer_args["pairs_every"] == 0
        if paired:
            rows[:2] = rng.choice(selection)
            pairs += 1
        photo, state = images[rows].copy(), states[rows].copy()
        y = labels[rows]
        if paired:
            nuisance = rng.uniform(.0, 2.5)
            if method != "unchanged":
                state[1, -2] = nuisance
        batch = model.batch(photo, state, [strings[index] for index in rows])
        batch[ACTION] = (torch.nn.functional.one_hot(torch.as_tensor(y, device=model.device), len(Action))
                         .float().unsqueeze(1)*2.-1.)
        model.policy.train()
        training.zero_grad(set_to_none=True)
        with model.autocast():
            imitation, equality = flow_losses(model.policy, batch, paired)
            loss = imitation+optimizer_args["consistency"]*equality if method == "paired_invariance" else imitation
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite {method} Flow Matching loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.weights.values(), 5.)
        training.step()
        frequencies.update(map(int, y))
        if (step+1) % 40 == 0 or step == optimizer_args["steps"]-1:
            row = dict(step=step+1, imitation=float(imitation.detach()), pair_distance=float(equality.detach()))
            loss_rows.append(row)
            print(json.dumps(dict(method=method, **row)), flush=True)
    model.policy.eval()
    return dict(loss=loss_rows, action_samples={Action(k).name: v for k, v in frequencies.items()}, pair_batches=pairs)


def execute(args):
    plan_file = args.output / "plan.json"
    plan = read(plan_file)
    if (plan["schema"] != SCHEMA or list(DISTANCES) != plan["distances"] or
            any(file_hash(Path(path)) != digest for path, digest in plan["inputs"].items())):
        raise ValueError("The reference adapter or frozen archive has changed")
    adapter = Path(plan["adapter"])
    training = [read_episode(Path(path), RESEARCH_SCHEMA, True) for path in plan["train"]]
    calib = [(Path(path), read_episode(Path(path), RESEARCH_SCHEMA, True)) for path in plan["calibration"]]
    test = [(record, archive_pair(Path(record["path"]))[0]) for record in plan["source_selection"]]
    torch.set_num_threads(2)
    model = model_for(args.device, RESEARCH_SCHEMA)
    results = {}
    for method in ("reference", *METHODS):
        model.restore(adapter)
        run = args.output / method
        run.mkdir(exist_ok=False)
        if method != "reference":
            fit = train_variant(model, method, training, plan["optimizer"], plan["seed"])
            output = run / "candidate_task.safetensors"
            metadata = task_adapter_metadata(adapter)
            save_file({k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k, v in model.weights.items()},
                      output, metadata=dict(base_revision=BASE_REVISION, view_schema=RESEARCH_SCHEMA,
                                            supports_annotated_target=metadata.get("supports_annotated_target", "false")))
            fit["sha256"] = file_hash(output)
            model.restore(output)
        else:
            fit = dict(sha256=file_hash(adapter), reference=True)
        save(run / "fit.json", fit)
        with torch.no_grad():
            calibration = evaluate(model, calib)
            selection = selection_report(model, test)
        unselected = [a for a in calib if a[1][2][0] in (Action.SELECT_LEFT, Action.SELECT_RIGHT)]
        results[method] = dict(calibration_pass=sum(row["correct"] for row in calibration),
                               calibration_count=sum(row["total"] for row in calibration),
                               calibration_select_inputs=len(unselected), selection=selection["counts"])
        save(run / "evaluation.json", results[method] | dict(calibration_steps=calibration, pairs=selection["pairs"]))
        print(json.dumps(dict(method=method, **results[method])), flush=True)
    save(args.output / "summary.json", dict(plan_sha256=hashlib.sha256(plan_file.read_bytes()).hexdigest(), results=results,
         scope="Input stress grid acts on held-out recorded observations; the known compact case is a development diagnostic."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    begin, fit = modes.add_parser("freeze"), modes.add_parser("fit")
    for field in ("origin", "adapter", "catalogue"):
        begin.add_argument("--"+field, type=Path, required=True)
    begin.add_argument("--archive", action="append", type=Path, default=[])
    begin.add_argument("--diagnostic", action="append", type=Path, default=[])
    begin.add_argument("--steps", type=int, default=240)
    begin.add_argument("--seed", type=int, default=713)
    begin.set_defaults(action=freeze)
    fit.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    fit.set_defaults(action=execute)
    for mode in (begin, fit):
        mode.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "freeze" and not 40 <= args.steps <= 1200:
        parser.error("Use a fixed whole-task training budget of 40 to 1200 steps")
    args.action(args)


if __name__ == "__main__":
    main()
