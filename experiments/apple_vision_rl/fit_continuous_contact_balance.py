"""Fit executable action prefixes on all admitted route stages, without phase inputs."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import fit_continuous_launch_balance as reference
from .continuous_chunk import ACTION_DIM, EXECUTE_STEPS, HORIZON, MAX_GAP_M, PERIOD_NS, normalize_actions, safe_actions
from .continuous_dataset import sha256
from .continuous_smolvla import (ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, ContinuousSmolVLA)
from .fit_continuous_smolvla import assemble
from .retimed_continuous_study import read, verify, write


METHODS = ("balanced_native_flow", "bounded_contact_flow")
GROUPS = ("launch", "approach", "close", "carry", "open", "return")
SEED = 32519
POSITION_WEIGHT = .85
JAW_TRACK_WEIGHT = .45
JAW_LIMIT_WEIGHT = .80


def curriculum_label(window, phases, launch):
    events = {name: stamp for stamp, name in phases}
    order = ("PREGRASP", "CLOSE", "DETACH", "RETREAT", "RELEASE", "STOW")
    if (len(events) != len(phases) or not all(name in events for name in order)
            or any(events[a] >= events[b] for a, b in zip(order, order[1:]))):
        raise ValueError("Expected the independently witnessed complete arm motion in order")
    t, end = window.stamp_ns, window.stamp_ns + HORIZON*PERIOD_NS
    before = events["PREGRASP"]-PERIOD_NS <= t and end < events["DETACH"]-PERIOD_NS
    after = t >= events["RETREAT"]+PERIOD_NS
    if not before and not after:
        # The legacy transfer event contains no commanded physical stem-breaking action.
        return None
    if t in launch:
        return "launch"
    gap, future = window.measured[7], window.actions[:, 6]
    if t < events["DETACH"]:
        if t >= events["CLOSE"] or float(gap-future.min()) > .003:
            return "close"
        return "approach"
    if float(future.max()-gap) > .003 or events["RELEASE"] <= t < events["STOW"]:
        return "open"
    return "carry" if t < events["RELEASE"] else "return"


def make_pools(train):
    pools = {}
    skipped = Counter()
    for r in train:
        tree = r["tree"]
        for w in r["windows"]:
            label = curriculum_label(w, r["phases"], r["launch"])
            if label is None:
                skipped[r["site"]] += 1
                continue
            pools.setdefault(label, defaultdict(list))[tree].append((w, r["instruction"]))
    if set(pools) != set(GROUPS) or min(sum(map(len, m.values())) for m in pools.values()) < 6:
        raise ValueError("Every action family needs measured trajectories; do not substitute a synthetic transition")
    return pools, dict(skipped)


def batches(pools, steps):
    rng = np.random.default_rng(SEED)
    for index in range(steps):
        selected = []
        for position in range(2):
            group = pools[GROUPS[(index*2 + position) % len(GROUPS)]]
            keys = sorted(group)
            cases = group[keys[int(rng.integers(len(keys)))]]
            selected.append(cases[int(rng.integers(len(cases)))])
        yield selected


def losses_on_clean(velocity, teacher, noise, time):
    if (teacher.shape != noise.shape or velocity.shape != teacher.shape or teacher.ndim != 3
            or teacher.shape[1:] != (HORIZON, ACTION_DIM) or time.shape != (len(teacher),)):
        raise ValueError("Require same-noise 16x7 native flow during training")
    # x_t=t*noise+(1-t)*teacher. A well calibrated field recovers teacher=x_t-t*v.
    clean = teacher + time[:, None, None]*(noise-teacher-velocity)
    prior = (clean[:, :EXECUTE_STEPS, :3] - teacher[:, :EXECUTE_STEPS, :3]).cumsum(dim=1)
    movement = F.huber_loss(prior, torch.zeros_like(prior), delta=.2)
    gap = clean[:, :, 6]
    jaw = F.huber_loss(gap[:, :EXECUTE_STEPS], teacher[:, :EXECUTE_STEPS, 6], delta=.20)
    envelope = F.relu(gap.abs()-1.).square().mean()
    return movement, jaw, envelope


def constrained_flow(actor, images, measured, prompt, labels):
    p = actor.policy
    core = p.model
    batch = actor.batch(images, measured, prompt)
    batch[ACTION] = torch.from_numpy(normalize_actions(labels)).to(actor.actor.device)
    actions = p.prepare_action(batch)
    noise, time = core.sample_noise(actions.shape, actions.device), core.sample_time(len(images), actions.device)
    captured = []
    hook = core.action_out_proj.register_forward_hook(lambda _mod, _inp, value: captured.append(value))
    try:
        with actor.actor.autocast():
            rgb, masks = p.prepare_images(batch)
            stock = core(rgb, masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK],
                         p.prepare_state(batch), actions, noise=noise, time=time)
    finally:
        hook.remove()
    if len(captured) != 1 or captured[0].shape != actions.shape or stock.shape != actions.shape:
        raise RuntimeError("Could not verify the native action field used by SmolVLA inference")
    cap = slice(0, ACTION_DIM)
    move, jaw, limit = losses_on_clean(captured[0][..., cap].float(), actions[..., cap], noise[..., cap], time)
    return stock[..., cap].float().mean() + POSITION_WEIGHT*move + JAW_TRACK_WEIGHT*jaw + JAW_LIMIT_WEIGHT*limit


def expanded(a):
    train, tests, _, pins = reference.corpus(a)
    inventory = read(Path(read(a.manifest)["inventory"]))
    trees = {s["site"]: s["tree"] for s in inventory["rows"]}
    held = {r["tree"] for r in tests} | {114}
    old = {r["tree"] for r in train}
    seen = set()
    for path in a.admit:
        admission = read(path)
        proof = Path(admission["latest_verified_route"])
        registered = read(proof)
        verify(registered["inputs"])
        pins[str(path)] = sha256(path)
        for site, row in sorted(admission["accepted"].items()):
            if (site not in registered["summary"]["new_sites"] or site in seen or Path(row["proof"]) != proof
                    or trees[site] in held | old):
                raise ValueError("The extended action cohort needs distinct newly witnessed training trees")
            item, sources = reference.episode(Path(row["episode"]), proof, trees)
            if item["site"] != site or item["stats"] != row["stats"]:
                raise ValueError("The original continuous admission's causal window statistics changed")
            verify(row["inputs"])
            pins |= sources | row["inputs"]
            train.append(item)
            seen.add(site)
            old.add(trees[site])
    if len(seen) < 3:
        raise ValueError("Require three new complete-route source trees for the action curriculum")
    entry = read(a.action_reference)["results"]["launch_balanced"]
    start = Path(entry["weights"])
    pins |= {str(start): entry["weights_sha256"], str(a.action_reference): sha256(a.action_reference),
             str(Path(__file__).resolve()): sha256(Path(__file__))}
    verify(pins)
    return train, tests, start, pins


def exact_metrics(records, tests):
    groups = defaultdict(list)
    for case in tests:
        scope = records[case["site"]]["records"]
        for window, row in zip(case["windows"], scope, strict=True):
            raw = np.asarray(row["predicted"][:EXECUTE_STEPS])
            issued = raw.copy()
            issued[:, 6] = np.clip(issued[:, 6], 0., MAX_GAP_M)
            try:
                safe_actions(issued)
            except ValueError:
                clamped_error = None
            else:
                exact = window.actions[:EXECUTE_STEPS]
                clamped_error = float(np.linalg.norm((issued[:, :3]-exact[:, :3]).sum(axis=0))*1000.)
            categories = ["all"]
            if "launch_projection_mm" in row:
                categories.append("launch")
            if row["teacher_action_at_anchor"] in ("ADVANCE", "CLOSE", "RELEASE"):
                categories.append(row["teacher_action_at_anchor"].lower())
            for key in categories:
                groups[key].append((row["prefix_endpoint_error_mm"], clamped_error, row["gap_step_error_mm"],
                                    row.get("launch_projection_mm", 0.) > 0.))
    def summary(rows):
        accepted = [y for _, y, *_ in rows if y is not None]
        return dict(n=len(rows), valid_unmodified=sum(x is not None for x, *_ in rows), valid_with_jaw_limit=len(accepted),
                    post_limit_endpoint_mean_mm=float(np.mean(accepted)) if accepted else None,
                    post_limit_endpoint_median_mm=float(np.median(accepted)) if accepted else None,
                    jaw_mean_mm=float(np.mean([r[2] for r in rows])), toward=sum(r[3] for r in rows))
    return {k: summary(v) for k, v in groups.items()}


def run(a):
    train, tests, initial, pins = expanded(a)
    pools, skipped = make_pools(train)
    a.output.mkdir(parents=True, exist_ok=False)
    roster = {key: {tree: len(items) for tree, items in value.items()} for key, value in pools.items()}
    write(a.output/"protocol.json", dict(inputs=pins, action_groups=roster, excluded_transition_windows=skipped,
        train_trees=sorted({r["tree"] for r in train}), test_trees=sorted({r["tree"] for r in tests}),
        steps=a.steps, methods=METHODS, scope="Source stages only label the offline draw, never enter the actor. "
        "Legacy detachment intervals are excluded; the actor receives two native RGB views, measured TCP/jaw and text."))
    print(json.dumps(dict(action_groups=roster, excluded_transition_windows=skipped)), flush=True)
    model = ContinuousSmolVLA(a.device)
    model.restore(initial)
    by_case = {"locked_start": reference.scores(model, tests)}
    results, traces = {}, {}
    for name in METHODS:
        model.restore(initial)
        weight = list(model.actor.weights.values())
        optimizer = torch.optim.AdamW(weight, lr=4.e-5)
        trace, losses = [], []
        for step, selected in enumerate(batches(pools, a.steps), 1):
            torch.manual_seed(SEED+step)
            model.policy.train()
            optimizer.zero_grad(set_to_none=True)
            batch = assemble(selected)
            loss = (model.train_loss(*batch) if name == METHODS[0] else constrained_flow(model, *batch))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(weight, 5., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
            if step % 48 == 0 or step == a.steps:
                row = dict(method=name, step=step, loss=float(np.mean(losses)))
                trace.append(row)
                losses.clear()
                print(json.dumps(row, allow_nan=False), flush=True)
        target = a.output/f"{name}.safetensors"
        model.checkpoint(target)
        model.restore(target)
        pins[str(target)] = sha256(target)
        results[name] = dict(weights=str(target), weights_sha256=pins[str(target)])
        traces[name] = trace
        by_case[name] = reference.scores(model, tests)
        del optimizer, loss
    verify(pins)
    scores = {method: exact_metrics(records, tests) for method, records in by_case.items()}
    write(a.output/"comparison.json", dict(inputs=pins, results=results, exact_prefix=scores, by_site=by_case,
        training=traces, scope="Held out by original tree. Offline only; no model-run pick is claimed."))
    print(json.dumps(scores, allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    path = lambda p: Path(p).resolve()
    for option in ("manifest", "initial", "slow-route", "action-reference", "output"):
        parser.add_argument("--"+option, type=path, required=True)
    parser.add_argument("--hold", nargs=2, action="append", required=True, type=path)
    parser.add_argument("--admit", action="append", required=True, type=path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--steps", type=int, choices=range(96, 513), default=240, metavar="96..512")
    torch.set_num_threads(2)
    run(parser.parse_args())
