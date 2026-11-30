"""Compare fresh, verified grasp-boundary data against matched legacy resampling."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
import torch
from lerobot.utils.constants import ACTION

from task_vla_policy import evaluate, flow_losses, model_for, read_episode, task_adapter_metadata
from task_vla_wire import ANNOTATED_INSTRUCTION, Action, RESEARCH_SCHEMA
from vla_policy import BASE_REVISION
from .catalog import file_hash
from .collect import verified_episode
from .grip_capture import SCHEMA as CAPTURE_SCHEMA
from .grip_evidence import preceding_frames
from .grip_phase_fit import SCHEMA as PHASE_SCHEMA, episode_edges, evaluate_live, transition_loss
from .joint_stations import read, save
from .stow_invariance import archive_pair, selection_report


SCHEMA = "verified-grip-data-ablation-v1"
MODES = ("prior", "legacy_resample", "fresh_parking")


def freeze(args):
    capture_path, origin_path = args.capture / "protocol.json", args.previous / "plan.json"
    capture, phase = read(capture_path), read(origin_path)
    if capture["schema"] != CAPTURE_SCHEMA or phase["schema"] != PHASE_SCHEMA:
        raise ValueError("Use the pinned collection and earlier phase comparison")
    if any(file_hash(Path(p)) != sha for p, sha in phase["inputs"].items()):
        raise ValueError("The earlier phase experiment's original inputs changed")
    catalog = Path(capture["catalogue"])
    plants = {r["site"]: r["tree"] for r in read(catalog)["sites"]}
    inputs = dict(phase["inputs"])
    inputs.update({str(p.resolve()): file_hash(p) for p in (capture_path, origin_path, Path(__file__), catalog,
                                                          Path(__file__).with_name("grip_evidence.py"))})
    split_data, outcomes = defaultdict(list), []
    for job in capture["rows"]:
        if job["split"] == "test":
            continue  # Never inspect test trajectories when selecting supervision or hyperparameters.
        result = args.capture / "teacher/records" / (job["id"]+".json")
        entry = read(result)
        if entry["job"] != job:
            raise ValueError("An episode does not match the frozen tree/pose assignment")
        inputs[str(result.resolve())] = file_hash(result)
        outcomes.append(dict(id=job["id"], tree=job["tree"], split=job["split"], status=entry["status"]))
        if entry["status"] != "accepted":
            continue
        episode = Path(entry["episode"])
        measured = verified_episode(episode, job["site"], entry["exit_code"])
        path = Path(measured["data"])
        if (file_hash(path) != entry["data_sha256"] or measured["actual_base_in_world"] != entry["actual_base_in_world"] or
                file_hash(episode / "harvest.json") != entry["ledger_sha256"]):
            raise ValueError("The physical contact-to-stow evidence changed")
        preceding_frames(episode, entry)
        split_data[job["split"]].append(dict(path=str(path), tree=job["tree"], id=job["id"], actual=measured["actual_base_in_world"]))
        inputs.update({str(p): file_hash(p) for p in (path, episode / "harvest.json", episode / "mission.json",
                                                     *sorted((episode / "whole_task/raw").glob("step_*.npz")))})
    prior = []
    for value in phase["train"]:
        with np.load(value, allow_pickle=False) as item:
            site = str(item["selected_site" if "selected_site" in item else "selected"].item())
        prior.append(dict(path=value, tree=plants[site]))
    train_trees = {r["tree"] for r in split_data["train"]}
    if len(train_trees) < 2 or train_trees.intersection({r["tree"] for r in prior} | {r["tree"] for r in phase["live"]}):
        raise ValueError("The new supervision needs at least two independent trees, disjoint from the previous live labels and training")
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "plan.json", dict(schema=SCHEMA, init=phase["init"], old_train=prior, old_cal=phase["calibration"],
         train=split_data["train"], calibration=split_data["calibration"], outcomes=outcomes,
         live=phase["live"], source_selection=phase["source_selection"],
         steps=240, seed=2317, lr=3e-5, inputs=inputs,
         scope="Fixed sampling/budget; change only the source of a defined fraction of annotated boundary pairs."))
    print(json.dumps(dict(new_train=len(split_data["train"]), train_trees=sorted(train_trees),
                          new_calibration=len(split_data["calibration"]))), flush=True)


def banks(named, base=0):
    result, offset = [defaultdict(list), defaultdict(list)], base
    for tree, (_, x, y, text) in named:
        edges = episode_edges(y, x)
        if text[0] == ANNOTATED_INSTRUCTION:
            for i, pair in enumerate(edges):
                result[i][tree].append(tuple(j+offset for j in pair))
        offset += len(y)
    return result


def coach(model, mode, old, fresh, plan):
    torch.manual_seed(plan["seed"])
    rng = np.random.default_rng(plan["seed"])
    optimizer = torch.optim.AdamW(model.weights.values(), lr=plan["lr"], fused=model.device.type == "cuda")
    all_episodes = [e for _, e in old+fresh]
    image, state, label = (np.concatenate([e[i] for e in all_episodes]) for i in range(3))
    text = [s for e in all_episodes for s in e[3]]
    count = sum(len(e[2]) for _, e in old)
    heads = [np.flatnonzero(label[:count] == a) for a in Action]
    selection = np.flatnonzero(np.isin(label[:count], (Action.SELECT_LEFT, Action.SELECT_RIGHT)))
    usual, rotated = banks(old), banks(fresh, count)
    samples, history, losses = Counter(), [], []
    model.policy.train()
    for step in range(plan["steps"]):
        indices = [rng.choice(heads[(4*step+k) % len(Action)]) for k in range(4)]
        kind = step % 6
        if kind < 4:
            # Both arms draw the same random quantiles, so all unrelated minibatch samples remain matched.
            bank = (rotated if mode == "fresh_parking" and kind >= 2 else usual)[kind % 2]
            keys = sorted(bank)
            t, e = rng.random(2)
            tree = keys[int(t*len(keys))]
            pool = bank[tree]
            indices[:2] = pool[int(e*len(pool))]
            samples[tree] += 1
        if kind == 4:
            indices[:2] = [rng.choice(selection)]*2
        features = state[indices].copy()
        if kind == 4:
            features[1, -2] = rng.uniform(0., 2.5)
        batch = model.batch(image[indices], features, [text[k] for k in indices])
        expected = torch.as_tensor(label[indices], device=model.device, dtype=torch.long)
        batch[ACTION] = torch.nn.functional.one_hot(expected, len(Action)).float().unsqueeze(1)*2.-1.
        optimizer.zero_grad(set_to_none=True)
        with model.autocast():
            loss, _ = (transition_loss(model.policy, batch, expected, .60) if kind < 4 else
                       flow_losses(model.policy, batch, kind == 4))
        if not torch.isfinite(loss):
            raise RuntimeError("The matched data-only experiment produced a nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.weights.values(), 5.)
        optimizer.step()
        losses.append(float(loss.detach()))
        if (step+1) % 40 == 0:
            item = dict(step=step+1, mean_flow=float(np.mean(losses)))
            history.append(item)
            losses.clear()
            print(json.dumps(dict(mode=mode, **item)), flush=True)
    model.policy.eval()
    return dict(history=history, pair_draws_by_tree=samples)


def fit(args):
    path = args.output / "plan.json"
    plan = read(path)
    if plan["schema"] != SCHEMA or any(file_hash(Path(p)) != sha for p, sha in plan["inputs"].items()):
        raise ValueError("A frozen input to the current data comparison changed")

    def load_path(name):
        return read_episode(Path(name), RESEARCH_SCHEMA, True)

    old, new = ([(item["tree"], load_path(item["path"])) for item in plan[key]] for key in ("old_train", "train"))
    calibration = {"legacy": [(f, load_path(f)) for f in plan["old_cal"]],
                   "fresh": [(r["path"], load_path(r["path"])) for r in plan["calibration"]]}
    selection = [(r, archive_pair(Path(r["path"]))[0]) for r in plan["source_selection"]]
    torch.set_num_threads(2)
    model = model_for(args.device, RESEARCH_SCHEMA)
    init = Path(plan["init"])
    metadata = task_adapter_metadata(init)
    rows = {}
    for mode in MODES:
        folder = args.output / mode
        folder.mkdir(exist_ok=False)
        model.restore(init)
        artifact, trained = init, None
        if mode != "prior":
            trained = coach(model, mode, old, new, plan)
            artifact = folder / "candidate_task.safetensors"
            save_file({k: v.detach().cpu().to(torch.bfloat16).contiguous() for k, v in model.weights.items()}, artifact,
                      metadata=dict(base_revision=BASE_REVISION, view_schema=RESEARCH_SCHEMA,
                                    supports_annotated_target=metadata["supports_annotated_target"]))
            model.restore(artifact)
        with torch.no_grad():
            scored = {k: evaluate(model, val) for k, val in calibration.items()}
            replay, refs = evaluate_live(model, plan["live"]), selection_report(model, selection)
        metrics = dict(sha256=file_hash(artifact), calibration={k: [sum(r[n] for r in val) for n in ("correct", "total")]
                       for k, val in scored.items()}, observed_actions=replay["totals"], selection=refs["counts"])
        save(folder / "evaluation.json", dict(**metrics, sample_ledger=trained, calibration_steps=scored,
                                              live_frames=replay["steps"], selection_stress=refs["pairs"]))
        rows[mode] = metrics
        print(json.dumps(dict(mode=mode, **metrics)), flush=True)
    save(args.output / "summary.json", dict(plan_sha256=file_hash(path), models=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, fn in (("freeze", freeze), ("fit", fit)):
        sub = commands.add_parser(command)
        sub.set_defaults(fn=fn)
        sub.add_argument("--output", required=True, type=Path)
        if command == "freeze":
            sub.add_argument("--capture", required=True, type=Path)
            sub.add_argument("--previous", required=True, type=Path)
        else:
            sub.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
