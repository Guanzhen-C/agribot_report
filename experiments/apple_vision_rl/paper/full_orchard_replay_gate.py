"""Warm-start small updates with rehearsal, then select using only validation."""

import argparse
import json
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .full_orchard_fitting import SCHEMA
from .joint_stations import read, save


def rehearsal_schedule(previous, added, seed, steps):
    rng = np.random.default_rng(seed)
    extra = [(n, i) for n, actions in enumerate(added) for i in range(len(actions))]
    by_phase = {}
    for n, actions in enumerate(previous):
        for i, label in enumerate(actions):
            by_phase.setdefault(int(label), []).append((n, i))
    if len(extra) > steps//2 or not extra or any(int(y) not in by_phase for a in added for y in a):
        raise ValueError("Rehearsal must cover each added action and retain its old phase")
    extra = [extra[i] for i in rng.permutation(len(extra))]
    for i in range(steps):
        if i % 2 == 0:
            n, j = extra[(i//2) % len(extra)]
            label = int(added[n][j])
            old = by_phase[label]
            yield [("old", *old[int(rng.integers(len(old)))]), ("new", n, j)]
        else:
            labels = sorted(by_phase)
            pools = [by_phase[labels[j % len(labels)]] for j in (i, i+1)]
            yield [("old", *p[int(rng.integers(len(p)))]) for p in pools]


def score_key(row):
    return row["complete"], row["correct"]


def run(protocol, baseline, output):
    import torch
    from lerobot.utils.constants import ACTION
    from safetensors.torch import save_file
    from task_vla_policy import Action, SEED, evaluate, model_for, read_episode, task_adapter_schema
    from vla_policy import BASE_REVISION

    previous_path = baseline/"training_protocol.json"
    scores = baseline/"phase_comparison.json"
    older, table, plan = map(read, (previous_path, scores, protocol))
    source = Path(older["original_split"])
    old = read(source)
    weights = Path(table["checkpoints"]["adjacent_physical_phases"])
    require_hashes(older["inputs"] | table["inputs"] | plan["inputs"] | old["inputs"])
    if (plan["schema"] != SCHEMA or plan["previous_split"] != str(source) or
            any(plan["groups"][r] != old["groups"][r] for r in ("validation", "test")) or
            plan["groups"]["training"] != [*old["groups"]["training"], *plan["added"]]):
        raise ValueError("Keep the previous validation and independent test, and verify the exact new train examples")
    schema = task_adapter_schema(weights)
    cohorts = {"old": old["groups"]["training"], "new": plan["added"],
               "validation": plan["groups"]["validation"], "test": plan["groups"]["test"]}

    def load(entries):
        return [(r["path"], read_episode(Path(r["path"]), schema, True)) for r in entries]

    rows = {role: load(entries) for role, entries in cohorts.items() if role != "test"}
    iterations, learning_rate = 128, 0.000008
    schedule = list(rehearsal_schedule(*[[a[2] for _, a in rows[k]] for k in ("old", "new")], SEED, iterations))
    inputs = fingerprints([previous_path, scores, protocol, source, weights, Path(__file__)]) | plan["inputs"] | table["inputs"]
    output.mkdir(parents=True, exist_ok=False)
    registration = output/"protocol.json"
    save(registration, dict(inputs=inputs, iterations=iterations, learning_rate=learning_rate, seed=SEED,
                            schedule=schedule, added_sites=[r["site"] for r in plan["added"]],
                            selection="Validation complete sequences, then correct actions; ties retain earlier weights."))
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.63)
    actor = model_for("cuda", schema)
    actor.restore(weights, view_schema=schema)

    def score(data):
        actor.policy.eval()
        torch.manual_seed(SEED)
        episodes = evaluate(actor, data)
        return dict(episodes=episodes, correct=sum(r["correct"] for r in episodes), total=sum(r["total"] for r in episodes),
                    complete=sum(r["correct"]==r["total"] for r in episodes))

    evaluated = [dict(step=0, validation=score(rows["validation"]))]
    if score_key(evaluated[0]["validation"]) != score_key(table["results"]["adjacent_physical_phases"]["validation"]):
        raise ValueError("Baseline validation could not be independently reproduced")
    best, selected = evaluated[0], weights
    optimizer = torch.optim.AdamW(actor.weights.values(), lr=learning_rate, fused=True)
    actor.policy.train()
    torch.manual_seed(SEED)
    for i, group in enumerate(schedule, 1):
        frames, state, labels, prompt = zip(*[(d[0][j], d[1][j], int(d[2][j]), d[3][j])
            for name,n,j in group for _,d in [rows[name][n]]], strict=True)
        batch = actor.batch(np.stack(frames), np.stack(state), list(prompt))
        targets = torch.as_tensor(labels, device=actor.device)
        batch[ACTION] = torch.nn.functional.one_hot(targets, len(Action)).float().unsqueeze(1)*2.-1.
        optimizer.zero_grad(set_to_none=True)
        with actor.autocast():
            loss = actor.policy.forward(batch)[0]
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite rehearsal loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.weights.values(), 5.)
        optimizer.step()
        if i % 32 != 0:
            continue
        rng = (torch.random.get_rng_state(), torch.cuda.get_rng_state())
        result = dict(step=i, validation=score(rows["validation"]))
        torch.random.set_rng_state(rng[0])
        torch.cuda.set_rng_state(rng[1])
        evaluated.append(result)
        print(json.dumps(dict(step=i, loss=loss.item(), validation=score_key(result["validation"]))), flush=True)
        if score_key(result["validation"]) > score_key(best["validation"]) or i == iterations:
            checkpoint = output/f"rehearsal_{i:03d}.safetensors"
            save_file({k:w.detach().to(device="cpu",dtype=torch.bfloat16).contiguous() for k,w in actor.weights.items()},
                      checkpoint, metadata=dict(base_revision=BASE_REVISION, view_schema=schema,
                      supports_annotated_target="true", checkpoint_scope="simulation_research_candidate"))
            if score_key(result["validation"]) > score_key(best["validation"]):
                best, selected = result, checkpoint
        actor.policy.train()

    actor.restore(selected, view_schema=schema)
    rechecked = score(rows["validation"])
    if score_key(rechecked) != score_key(best["validation"]):
        best, selected, rechecked = evaluated[0], weights, evaluated[0]["validation"]
        actor.restore(weights, view_schema=schema)
    frozen = output/"selection.json"
    save(frozen, dict(selected_checkpoint=str(selected), selected_step=best["step"], validation=rechecked,
                      candidate_validation=evaluated, inputs=inputs | fingerprints([registration, selected])))
    pinned = fingerprints([frozen, selected])
    test = score(load(cohorts["test"]))
    require_hashes(inputs | pinned)
    save(output/"evaluation.json", dict(selection=str(frozen), test=test, inputs=pinned,
         scope="Offline action evaluation. Test used only after selection; no closed-loop or real-vehicle claim."))
    print(json.dumps(dict(selected_step=best["step"], validation=score_key(rechecked), test=score_key(test))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("protocol", "baseline", "output"):
        p.add_argument("--"+field, type=lambda x: Path(x).resolve(), required=True)
    a = p.parse_args()
    run(a.protocol, a.baseline, a.output)
