"""Replay the frozen V15 update indices without retraining or changing the adapter."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from task_vla_wire import ANNOTATED_INSTRUCTION, Action

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session


SCHEMA = "vla-v15-postretreat-training-coverage-v146"
PAIRED = ((Action.ADVANCE, Action.CLOSE), (Action.CLOSE, Action.DETACH))
TRANSFER = (Action.RETREAT, Action.MOVE_TO_TRAY)


def adjacent(labels, a, b):
    where, = np.flatnonzero((labels[:-1] == a) & (labels[1:] == b)).tolist()
    return where, where+1


def replay(episodes, steps, seed):
    rng = np.random.default_rng(seed)
    labels, owners = [], []
    legacy_boundary = 0
    banks = {split: [defaultdict(list) for _ in PAIRED] for split in ("old_train", "train")}
    for i, episode in enumerate(episodes):
        split, tree, actions, text = episode
        adjacent(actions, *TRANSFER)
        if text == ANNOTATED_INSTRUCTION:
            for k, boundary in enumerate(PAIRED):
                pair = adjacent(actions, *boundary)
                banks[split][k][tree].append([idx+len(labels) for idx in pair])
        labels.extend(actions)
        owners.extend([i]*len(actions))
        if split == "old_train":
            legacy_boundary = len(labels)
        elif any(e[0] != "train" for e in episodes[i:]):
            raise ValueError("The legacy labels must come before the fresh ones")
    if not legacy_boundary or legacy_boundary == len(labels) or any(not b for group in banks.values() for b in group):
        raise ValueError("Both original source banks must be present")
    labels = np.asarray(labels)
    heads = [np.flatnonzero(labels[:legacy_boundary] == a) for a in Action]
    selection = np.flatnonzero(np.isin(labels[:legacy_boundary], (Action.SELECT_LEFT, Action.SELECT_RIGHT)))
    tree_draws, ledger, sampled = Counter(), [], defaultdict(Counter)
    distinct = defaultdict(lambda: defaultdict(set))
    for step in range(steps):
        indices = [rng.choice(heads[(4*step+k) % len(Action)]) for k in range(4)]
        kind = step % 6
        if kind < 4:
            bank = banks["train" if kind >= 2 else "old_train"][kind % 2]
            keys = sorted(bank)
            t, e = rng.random(2)
            tree = keys[int(t*len(keys))]
            pool = bank[tree]
            indices[:2] = pool[int(e*len(pool))]
            tree_draws[str(tree)] += 1
        if kind == 4:
            indices[:2] = [rng.choice(selection)]*2
            rng.uniform(0., 2.5)  # The original feedback perturbation consumes this draw.
        for j in indices:
            owner = owners[j]
            split = episodes[owner][0]
            action = Action(int(labels[j])).name
            sampled[split][action] += 1
            distinct[split][action].add(owner)
        ledger.append([int(j) for j in indices])
    return dict(tree_draws=tree_draws, sampled=sampled,
                distinct={k: {a: len(v) for a, v in rows.items()} for k, rows in distinct.items()},
                ledger=ledger)


def audit(fit, out):
    plan_path = fit / "plan.json"
    eval_path = fit / "fresh_parking/evaluation.json"
    adapter = fit / "fresh_parking/candidate_task.safetensors"
    plan, evaluated = read(plan_path), read(eval_path)
    if plan["schema"] != "verified-grip-data-ablation-v1":
        raise ValueError("Use the original V15 grip data comparison")
    expected = plan["inputs"]
    signed = fingerprints([plan_path, eval_path, adapter, Path(__file__)])
    if signed[str(adapter)] != evaluated["sha256"]:
        raise ValueError("The evaluated adapter must be the original fitted artifact")
    original = [Path(__file__).with_name(n) for n in ("grip_data_fit.py", "grip_phase_fit.py")]
    rows = [(k, e) for k in ("old_train", "train") for e in plan[k]]
    original += [Path(e["path"]) for _, e in rows]
    actual = fingerprints(original)
    if any(expected.get(k) != v for k, v in actual.items()):
        raise ValueError("Original sampler source or demonstration bytes changed")
    signed |= actual
    episodes, source = [], []
    for k, row in rows:
        path = Path(row["path"])
        with np.load(path, allow_pickle=False) as obs:
            labels, instruction = obs["actions"], str(obs["instruction"].item())
        if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer) or np.any(
                (labels < 0) | (labels >= len(Action))):
            raise ValueError(f"Invalid action stream: {path}")
        source.append(dict(split=k, path=str(path), tree=row["tree"], count=len(labels),
                           global_offset=sum(len(ep[2]) for ep in episodes),
                           transfer_indices=adjacent(labels, *TRANSFER)))
        episodes.append((k, row["tree"], labels, instruction))
    result = replay(episodes, plan["steps"], plan["seed"])
    if result["tree_draws"] != evaluated["sample_ledger"]["pair_draws_by_tree"]:
        raise ValueError("The seed replay must reproduce the original training's recorded tree counts")
    if out.exists():
        raise FileExistsError(out)
    require_hashes(signed)
    report = dict(schema=SCHEMA, inputs=signed, adapter_sha256=evaluated["sha256"], sources=source,
                  steps=plan["steps"], seed=plan["seed"], **result,
                  scope="Exact NumPy-index replay of the archived V15 fine-tune, with tree-draw parity. "
                        "No new optimizer steps, neural inference, or claims about the base checkpoint's data.")
    save(out, report)
    print(json.dumps(dict(steps=report["steps"], sampled=result["sampled"], distinct=result["distinct"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "output"):
        parser.add_argument("--"+key, type=lambda v: Path(v).resolve(), required=True)
    args = parser.parse_args()
    with sealed_hash_session():
        audit(args.fit, args.output)
