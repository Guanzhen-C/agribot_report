"""Match SmolVLA updates across data, duration and measured custody objectives."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from task_vla_wire import Action, RESEARCH_SCHEMA
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .sealed_hash_session import sealed_hash_session


SCHEMA = "native-custody-transfer-ablation-v148"
CAPTURE = "orchard-custody-transfer-capture-v147"
MODES = ("legacy_flow", "measured_flow", "measured_contrast")
TRANSFER = (Action.RETREAT, Action.MOVE_TO_TRAY, Action.RELEASE)
TRANSFER_PHASE = dict(zip(TRANSFER, ("attached", "clear", "over_tray"), strict=True))
STEPS, SEED, LR = 96, 18497, 2e-5
PAIR_MARGIN, PAIR_WEIGHT = .60, .45


def transfer_start(labels):
    i, = [i for i in range(len(labels)-2) if tuple(labels[i:i+3]) == TRANSFER]
    return i


def sample_indices(entries, use_measured, steps, seed):
    """Both banks use the same action types, phase schedule and random quantiles."""
    heads, transfers = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for s, (tree, labels, origin) in enumerate(entries):
        i = transfer_start(labels)
        transfers[origin][tree].append((s, i))
        if origin == "legacy":
            for j, a in enumerate(labels):
                heads[Action(int(a))].append((s, j))
    if set(heads) != set(Action):
        raise ValueError("Preserve every action in the matched rehearsal")
    bank = transfers["measured" if use_measured else "legacy"]
    trees = sorted(bank)
    if not trees:
        raise ValueError("No transfer supervision")
    gen = np.random.default_rng(seed)
    for step in range(steps):
        indices = []
        for k in range(4):
            items = heads[Action((4*step+k) % len(Action))]
            indices.append(items[int(gen.random()*len(items))])
        t, sample = gen.random(2)
        paired = step % 2 == 0
        if paired:
            pool = bank[trees[int(t*len(trees))]]
            s, i = pool[int(sample*len(pool))]
            i += (step//2) % 2
            indices[:2] = [(s, i), (s, i+1)]
        yield dict(step=step+1, paired=paired, indices=indices,
                   actions=[Action(int(entries[s][1][i])).name for s, i in indices])


def labels(path):
    with np.load(path, allow_pickle=False) as z:
        return z["actions"]


def freeze(source, previous, diagnosis, out):
    protocol, old, diag = (source / "protocol.json", previous / "plan.json", diagnosis)
    cap, v15, past = map(read, (protocol, old, diag))
    if (cap["schema"] != CAPTURE or v15["schema"] != "verified-grip-data-ablation-v1" or
            past["schema"] != "frozen-vla-clear-phase-admission-diagnostic"):
        raise ValueError("Use the original sealed protocol, V15 fit and previously completed diagnostic")
    live_digest = past["adapter_sha256"]
    init = previous / "fresh_parking/candidate_task.safetensors"
    plan_inputs = fingerprints([protocol, source / "seal.json", old, diag, init, Path(__file__),
                                *[Path(__file__).with_name(n) for n in ("grip_phase_fit.py", "orchard_custody_capture.py")],
                                Path(__file__).parents[1] / "task_vla_policy.py",
                                Path(__file__).parents[1] / "task_vla_wire.py"])
    require_hashes(read(source / "seal.json")["inputs"])
    if plan_inputs[str(init)] != live_digest:
        raise ValueError("The active measured adapter must initialize every optimizer")
    examples = []
    for fold in ("old_train", "train"):
        for row in v15[fold]:
            source_demo = Path(row["path"])
            direct = fingerprints([source_demo])
            if any(v15["inputs"].get(k) != h for k, h in direct.items()):
                raise ValueError("Archived V15 data changed")
            plan_inputs |= direct
            examples.append(dict(tree=row["tree"], path=str(source_demo),
                                 origin="legacy" if fold == "old_train" else "measured", capture="V15"))
    pending_test = [r for r in cap["jobs"] if r["split"] == "test"]
    fresh = []
    if {r["tree"] for r in pending_test} & {e["tree"] for e in examples}:
        raise ValueError("A held-out teacher tree overlaps the archived V15 fitting data")
    for job in (r for r in cap["jobs"] if r["split"] == "train"):
        path = source / "attempts" / (job["id"]+".json")
        history = read(path)
        if history["job"] != job:
            raise ValueError("Training acquisition disagrees with its registered park")
        plan_inputs |= history["inputs"] | fingerprints([path])
        if history["status"] == "verified":
            fresh.append(dict(tree=job["tree"], path=history["data"], origin="measured", capture=job["id"]))
    if len({r["tree"] for r in fresh}) < 2:
        raise ValueError("Need independent measured transfers on at least two new training trees")
    examples += fresh
    holdout = {r["tree"] for r in pending_test}
    if holdout & {e["tree"] for e in examples} or len(holdout) < 3:
        raise ValueError("Hold out multiple complete trees in both layouts")
    require_hashes(plan_inputs)
    training = [(e["tree"], labels(e["path"]), e["origin"]) for e in examples]
    legacy = list(sample_indices(training, False, 2*STEPS, SEED))
    measured = list(sample_indices(training, True, STEPS, SEED))
    check_schedules(legacy, measured)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "schedule.json", dict(legacy=legacy, measured=measured))
    save(out / "plan.json", dict(schema=SCHEMA, inputs=plan_inputs | fingerprints([out / "schedule.json"]),
         source=str(source), diagnosis=str(diag), init=str(init), rehearsal_examples=examples, test_jobs=pending_test,
         seed=SEED, steps=STEPS, lr=LR, pair_margin=PAIR_MARGIN, pair_weight=PAIR_WEIGHT,
         scope="Same initialization, state/wrist/overview/instruction contract and optimizer. "
               "The same-count legacy and measured arms use identical action types; compare fresh transfer source then "
               "the same data plus paired action ranking. A later legacy snapshot tests additional identical-schedule updates. "
               "No evaluation images or stage names enter fitting."))
    save(out / "seal.json", dict(inputs=fingerprints([out / "plan.json"])))
    print(json.dumps(dict(train_episodes=len(examples), accepted_new_episodes=len(fresh), withheld_jobs=len(pending_test),
                          optimizer_steps=dict(legacy=2*STEPS, matched=STEPS))), flush=True)


def check_schedules(legacy, measured):
    for a, b in zip(legacy[:len(measured)], measured, strict=True):
        if (a["step"] != b["step"] or a["paired"] != b["paired"] or a["actions"] != b["actions"] or
                (a["indices"][2:] != b["indices"][2:] if a["paired"] else a["indices"] != b["indices"])):
            raise ValueError("Keep actions, time and rehearsal samples identical across the matched arms")


def verify(root):
    require_hashes(read(root / "seal.json")["inputs"])
    plan = read(root / "plan.json")
    if plan["schema"] != SCHEMA or plan["steps"] != STEPS:
        raise ValueError("Training registration changed")
    require_hashes(plan["inputs"])
    return plan


def fit(root, device):
    import torch
    from lerobot.utils.constants import ACTION
    from safetensors.torch import save_file
    from task_vla_policy import flow_losses, model_for, read_episode, task_adapter_metadata
    from vla_policy import BASE_REVISION
    from .grip_phase_fit import transition_loss

    plan = verify(root)
    torch.set_num_threads(2)
    sources = plan["rehearsal_examples"]
    data = [read_episode(Path(r["path"]), RESEARCH_SCHEMA, True) for r in sources]
    indices = read(root / "schedule.json")
    check_schedules(indices["legacy"], indices["measured"])
    init = Path(plan["init"])
    model = model_for(device, RESEARCH_SCHEMA)
    meta = task_adapter_metadata(init)
    reports = {}
    for mode in MODES:
        torch.manual_seed(plan["seed"])
        model.restore(init)
        model.policy.train()
        opt = torch.optim.AdamW(model.weights.values(), lr=plan["lr"], fused=model.device.type == "cuda")
        directory = root / mode
        directory.mkdir(exist_ok=False)
        trace, losses = [], []
        exposure = Counter()
        for update in indices["legacy" if mode == "legacy_flow" else "measured"]:
            samples = update["indices"]
            xs, vs, texts, ys = zip(*[(data[s][0][i], data[s][1][i], data[s][3][i],
                                      int(data[s][2][i])) for s, i in samples], strict=True)
            if update["actions"] != [Action(y).name for y in ys]:
                raise ValueError("Batch labels disagree with their frozen sample indices")
            batch = model.batch(np.stack(xs), np.stack(vs), list(texts))
            target = torch.as_tensor(ys, dtype=torch.long, device=model.device)
            batch[ACTION] = torch.nn.functional.one_hot(target, len(Action)).float().unsqueeze(1)*2.-1.
            opt.zero_grad(set_to_none=True)
            with model.autocast():
                if update["paired"]:
                    flow, pair = transition_loss(model.policy, batch, target, plan["pair_margin"])
                    loss = flow+plan["pair_weight"]*pair if mode == "measured_contrast" else flow
                else:
                    flow, _ = flow_losses(model.policy, batch, False)
                    pair = None
                    loss = flow
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite matched SmolVLA update")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.weights.values(), 5.)
            opt.step()
            for s, i in samples:
                exposure[(sources[s]["capture"], Action(int(data[s][2][i])).name)] += 1
            losses.append((float(flow.detach()), float(pair.detach()) if pair is not None else None))
            step = update["step"]
            if step % 24 == 0:
                event = dict(step=step, flow=float(np.mean([f for f, _ in losses])),
                             pair_margin_loss=float(np.mean([m for _, m in losses if m is not None])))
                trace.append(event)
                print(json.dumps(dict(mode=mode, **event)), flush=True)
                losses.clear()
            if step in (STEPS, 2*STEPS):
                output = directory / f"step_{step}.safetensors"
                save_file({k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k, v in model.weights.items()},
                          output, metadata=dict(base_revision=BASE_REVISION, view_schema=RESEARCH_SCHEMA,
                                                supports_annotated_target=meta["supports_annotated_target"]))
                witness = directory / f"step_{step}.json"
                signed = fingerprints([output])
                save(witness, dict(mode=mode, step=step, adapter=str(output), inputs=signed,
                     exposures=[[list(k), v] for k, v in sorted(exposure.items())], trace=trace.copy()))
                reports[f"{mode}_{step}"] = str(witness)
    checkpoint = [Path(w) for w in reports.values()]
    signed = fingerprints([root / "plan.json", root / "seal.json", *checkpoint])
    for path in checkpoint:
        signed |= read(path)["inputs"]
    save(root / "frozen_models.json", dict(inputs=signed, models=reports,
                                          scope="Both legacy snapshots and both matched variants retained without test selection."))


def score(model, views, states, command, expected):
    from vla_policy import MIN_MARGIN, verdict

    values, = model.scores(views[None], states[None], [command])
    observed, margin = verdict(values, len(Action))
    accepted = margin >= MIN_MARGIN
    rank = list(np.argsort(values)[::-1]).index(int(expected))+1
    return dict(expected=expected.name, action=Action(observed).name, rank=rank, margin=margin,
                accepted=accepted, passed=accepted and expected == observed, scores=values.tolist())


def evaluate(root, out, device):
    import torch
    from task_vla_policy import model_for, read_episode

    plan = verify(root)
    models = read(root / "frozen_models.json")
    require_hashes(models["inputs"])
    captured = Path(plan["source"]) / "verified_custody.json"
    bench = read(captured)
    require_hashes(bench["inputs"])
    held = [r for r in bench["cases"] if r["job"]["split"] == "test"]
    if bench["schema"] != CAPTURE or [r["job"] for r in held] != plan["test_jobs"] or out.exists():
        raise ValueError("Report every frozen held-out slot in a new result")
    past = read(Path(plan["diagnosis"]))
    require_hashes(past["inputs"])
    same_cases = [r for r in past["rows"] if r["clear"] is not None]
    live_bytes = fingerprints([Path(r["clear"]["path"]) for r in same_cases])
    if any(past["inputs"].get(k) != v for k, v in live_bytes.items()):
        raise ValueError("The diagnostic must use exact previously recorded native observations")
    variants = {"frozen": plan["init"]} | {k: read(Path(v))["adapter"] for k, v in models["models"].items()}
    torch.set_num_threads(2)
    model = model_for(device, RESEARCH_SCHEMA)
    battery = [(r, read_episode(Path(r["data"]), RESEARCH_SCHEMA, True) if r["data"] else None) for r in held]
    reports, stats, earlier = {}, {}, {}
    with torch.no_grad():
        for v, adapter in variants.items():
            model.restore(Path(adapter))
            results, diagnostic = [], []
            for r, b in battery:
                steps = [] if b is None else [score(model, x, s, text, Action(int(a)))
                         for x, s, a, text in zip(*b, strict=True)]
                by_stage = {TRANSFER_PHASE[Action[p["expected"]]]: p for p in steps if Action[p["expected"]] in TRANSFER}
                results.append(dict(job=r["job"], status=r["status"], cause=r.get("error"), steps=steps, transfer=by_stage))
            for row in same_cases:
                with np.load(row["clear"]["path"], allow_pickle=False) as data:
                    item = score(model, data["views"], data["state"], data["instruction"].item(), Action.MOVE_TO_TRAY)
                diagnostic.append(dict(case=row["case"], original_action=row["clear"]["action"],
                                       original_margin=row["clear"]["margin"], **item))
            reports[v], earlier[v] = results, diagnostic
            clear = [r["transfer"]["clear"] for r in results if "clear" in r["transfer"]]
            handoff = [r["transfer"] for r in results if "clear" in r["transfer"]]
            stats[v] = dict(assigned=len(results), scoreable=len(clear),
                            clear_pass=sum(p["passed"] for p in clear),
                            wrong_clear_high=sum(p["accepted"] and not p["passed"] for p in clear),
                            transfer_all=sum(all(p["passed"] for p in stage.values()) for stage in handoff),
                            full_teacher_correct=sum(bool(r["steps"]) and all(p["passed"] for p in r["steps"]) for r in results),
                            diagnostic_clear_pass=sum(r["passed"] for r in diagnostic),
                            diagnostic_clear_total=len(diagnostic))
            print(json.dumps(dict(mode=v, **stats[v])), flush=True)
    frozen = earlier["frozen"]
    if any(r["action"] != r["original_action"] or abs(r["margin"]-r["original_margin"]) > .02 for r in frozen):
        raise ValueError("Frozen CUDA baseline did not reproduce the native action logs with the original adapter")
    signed = models["inputs"] | bench["inputs"] | past["inputs"] | fingerprints([captured, root / "frozen_models.json"])
    require_hashes(signed)
    save(out, dict(schema=SCHEMA, inputs=signed, reports=reports, earlier_native_replay=earlier, summary=stats,
                   scope="Frozen teacher observations of independent parks plus a separate exposed native replay. "
                         "No counterfactual prediction was executed; this is not physical transfer success."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("freeze", "fit", "evaluate"))
    for k in ("root", "source", "previous", "diagnosis", "output"):
        p.add_argument("--"+k, type=lambda v: Path(v).resolve(), required=k == "root")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    with sealed_hash_session():
        if a.mode == "freeze":
            freeze(a.source, a.previous, a.diagnosis, a.root)
        elif a.mode == "fit":
            fit(a.root, a.device)
        else:
            evaluate(a.root, a.output, a.device)
