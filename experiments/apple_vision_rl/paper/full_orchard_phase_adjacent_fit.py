"""Fit matched VLA heads with and without measured adjacent-stage separation."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .full_orchard_fitting import SCHEMA
from .full_orchard_transition_fit import paired_loss
from .joint_stations import read, save


def schedule(demos, actions, transitions, seed, steps):
    rng = np.random.default_rng(seed)
    buckets = [[] for _ in range(actions)]
    examples = [[] for _ in transitions]
    for episode, labels in enumerate(demos):
        for i, label in enumerate(labels):
            buckets[int(label)].append((episode, i))
        for group, (left, right) in zip(examples, transitions, strict=True):
            first, second = np.flatnonzero(labels == left), np.flatnonzero(labels == right)
            if len(first) == len(second) == 1 and second[0] == first[0]+1:
                group.append([(episode, int(first[0])), (episode, int(second[0]))])
    if not all(buckets) or not all(examples):
        raise ValueError("Need all actions and measured adjacent examples for every transition")
    for step in range(steps):
        if step % 3 == 0:
            j = (step//3) % len(examples)
            transition = transitions[j]
            pairs = examples[j]
            indices = pairs[int(rng.integers(len(pairs)))]
        else:
            transition = None
            groups = [buckets[(step*2+i) % actions] for i in (0, 1)]
            indices = [g[int(rng.integers(len(g)))] for g in groups]
        yield dict(step=step+1, transition=transition, indices=indices)


def fit(protocol, out, steps):
    import torch
    from lerobot.utils.constants import ACTION
    from safetensors.torch import save_file
    from task_vla_policy import Action, SEED, evaluate, model_for, read_episode, task_adapter_schema
    from vla_policy import BASE_REVISION

    plan = read(protocol)
    require_hashes(plan["inputs"])
    roles = ("training", "validation", "test")
    groups = plan["groups"]
    trees = [set(r["tree"] for r in groups[k]) for k in roles]
    if (plan["schema"] != SCHEMA or not all(trees) or trees[0] & trees[1] or trees[0] & trees[2] or
            trees[1] & trees[2] or not any(r["source"] == "full_route" for r in groups["training"])):
        raise ValueError("Require the frozen tree-disjoint original-route protocol")
    initial = Path(plan["init"])
    schema = task_adapter_schema(initial)
    datasets = {k: [(r["path"], read_episode(Path(r["path"]), schema, True)) for r in groups[k]] for k in roles}
    demos = [d for _, d in datasets["training"]]
    transitions = [(int(a), int(b)) for a, b in ((Action.ADVANCE, Action.CLOSE), (Action.CLOSE, Action.DETACH),
                   (Action.DETACH, Action.RETREAT), (Action.RETREAT, Action.MOVE_TO_TRAY))]
    batches = list(schedule([d[2] for d in demos], len(Action), transitions, SEED, steps))
    lr, weights = .00008, {"matched_flow": 0., "adjacent_physical_phases": .35}
    out.mkdir(parents=True, exist_ok=False)
    registration = out/"training_protocol.json"
    seen = Counter("-".join(Action(a).name for a in row["transition"]) for row in batches if row["transition"])
    bundle = Path(__file__).resolve().parents[1]
    save(registration, dict(inputs=fingerprints([protocol, initial, Path(__file__),
         Path(__file__).with_name("full_orchard_transition_fit.py"), bundle/"task_vla_policy.py", bundle/"vla_policy.py"]),
         original_split=str(protocol),
         steps=steps, seed=SEED, learning_rate=lr, weights=weights, adjacent_pairs=seen, schedule=batches,
         scope="Matched schedule and initial weights, changing only adjacent-phase separation. No release or control."))
    torch.set_num_threads(2)
    actor = model_for("cuda", schema)

    def score():
        actor.policy.eval()
        result = {}
        for key in roles[1:]:
            torch.manual_seed(SEED)
            episodes = evaluate(actor, datasets[key])
            result[key] = dict(episodes=episodes, correct=sum(a["correct"] for a in episodes),
                               total=sum(a["total"] for a in episodes),
                               complete=sum(a["correct"] == a["total"] for a in episodes))
        return result

    actor.restore(initial, view_schema=schema)
    results, checkpoints = {"initial": score()}, {}
    for role, weight in weights.items():
        torch.manual_seed(SEED)
        actor.restore(initial, view_schema=schema)
        actor.policy.train()
        optimizer = torch.optim.AdamW(actor.weights.values(), lr=lr, fused=True)
        start = time.monotonic()
        for row in batches:
            frames, states, classes, prompts = zip(*[(demos[i][0][j], demos[i][1][j], int(demos[i][2][j]),
                         demos[i][3][j]) for i, j in row["indices"]], strict=True)
            batch = actor.batch(np.stack(frames), np.stack(states), list(prompts))
            labels = torch.as_tensor(classes, device=actor.device)
            batch[ACTION] = torch.nn.functional.one_hot(labels, len(Action)).float().unsqueeze(1)*2.-1.
            optimizer.zero_grad(set_to_none=True)
            left, right = row["transition"] or transitions[0]
            with actor.autocast():
                loss, margin = paired_loss(actor.policy, batch, labels, bool(row["transition"]), weight,
                                           len(Action), left, right)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite adjacent-phase adaptation loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.weights.values(), 5.)
            optimizer.step()
            if row["step"] % 64 == 0 or row["step"] == steps:
                print(json.dumps(dict(role=role, step=row["step"], loss=loss.item(),
                                      margin=margin.item(), elapsed_sec=time.monotonic()-start)), flush=True)
        checkpoint = out/(role+".safetensors")
        save_file({key: w.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for key, w in actor.weights.items()},
                  checkpoint, metadata=dict(base_revision=BASE_REVISION, view_schema=schema,
                              supports_annotated_target="true", checkpoint_scope="simulation_research_candidate"))
        checkpoints[role] = str(checkpoint)
        actor.restore(checkpoint, view_schema=schema)
        results[role] = score()
        save(out/(role+"_evaluation.json"), results[role])
    require_hashes(plan["inputs"] | read(registration)["inputs"])
    save(out/"phase_comparison.json", dict(checkpoints=checkpoints, results=results,
         inputs=fingerprints([registration, *map(Path, checkpoints.values())]),
         scope="Independent held-out offline action evaluation, not a closed-loop success rate or release."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol", "output"):
        p.add_argument("--"+key, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--steps", type=int, default=512)
    args = p.parse_args()
    if args.steps < 64:
        p.error("Use at least 64 optimization steps")
    fit(args.protocol, args.output, args.steps)
