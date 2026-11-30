"""Contrast adjacent measured advance, stem and contact states in the VLA expert."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

from task_vla_policy import evaluate, flow_losses, model_for, read_episode, task_adapter_metadata
from task_vla_wire import ALLOWED, Action, RESEARCH_SCHEMA, STATE_DIMS, VIEW_SHAPE
from vla_policy import BASE_REVISION, MIN_MARGIN, verdict
from .catalog import file_hash
from .joint_stations import read, save
from .stow_invariance import archive_pair, selection_report


SCHEMA = "grip-phase-contrast-v1"
MODES = ("prior", "flow_only", "phase_contrast")
BOUNDARIES = ((Action.ADVANCE, Action.CLOSE), (Action.CLOSE, Action.DETACH))


def episode_edges(actions, state):
    pairs = []
    for a, b in BOUNDARIES:
        locations = np.flatnonzero((actions[:-1] == a) & (actions[1:] == b))
        index, = locations.tolist()
        pairs.append((index, index+1))
    if not (state[pairs[1][0], 24] == 0. and state[pairs[1][1], 24] > 0.):
        raise ValueError("Demonstration does not record the physical CLOSE-to-contact transition")
    return pairs


def live_frames(run, trees):
    mission, ledger = run / "mission.json", run / "harvest.json"
    scene, harvest = read(mission)["manifest"], read(ledger)
    sites = {name for name in (scene["paper_target_site"], scene.get("paper_context_site")) if name is not None}
    tree, = {trees[name] for name in sites}
    if harvest["vla"]["view_schema"] != RESEARCH_SCHEMA:
        raise ValueError("Archived phase test differs from the runtime sensor schema")
    paths, steps, confirmed = [mission, ledger], [], set()
    for event in harvest["events"]:
        if event["event"] == "stem_contacts_confirmed":
            confirmed.add(event["model"])
        if event["event"] != "task_policy_step":
            continue
        phase = event["guard_state"]
        if phase == "contact" and event["model"] not in confirmed:
            raise ValueError("Archived contact step has no logged bilateral stem confirmation")
        path = run / event["model_input"]
        paths.append(path)
        steps.append(dict(phase=phase, step=event["step"], input=str(path), runtime_action=event["action"],
                          runtime_margin=event["margin"], expected=[int(a) for a in ALLOWED[phase]]))
    if not steps:
        raise ValueError("No observed VLA steps in registered live run")
    return dict(run=str(run), tree=tree, steps=steps), paths


def freeze(args):
    source = args.stow.resolve()
    plan_path, stow = source / "plan.json", read(source / "plan.json")
    fit = source / "nuisance_aug/fit.json"
    init = fit.parent / "candidate_task.safetensors"
    if file_hash(init) != read(fit)["sha256"] or stow["schema"] != "stow-counterfactual-flow-v1":
        raise ValueError("Use the pinned stow-augmentation-only candidate")
    trees = {r["site"]: r["tree"] for r in read(args.catalogue)["sites"]}
    inputs = [plan_path, fit, init, Path(__file__), args.catalogue]
    trained_trees = set()
    for name in stow["train"]+stow["calibration"]:
        path = Path(name)
        if file_hash(path) != stow["inputs"][name]:
            raise ValueError("Original training or calibration data changed")
        inputs.append(path)
        with np.load(path, allow_pickle=False) as archive:
            key = "selected_site" if "selected_site" in archive else "selected"
            trained_trees.add(trees[str(archive[key].item())])
    cases = []
    for path in args.archive:
        case, files = live_frames(path.resolve(), trees)
        if case["tree"] in trained_trees or any(r["run"] == case["run"] for r in cases):
            raise ValueError("The live audit archive repeats or overlaps supervision trees")
        cases.append(case)
        inputs.extend(files)
    for record in stow["source_selection"]:
        _, files = archive_pair(Path(record["path"]))
        if any(file_hash(p) != stow["inputs"][str(p.resolve())] for p in files):
            raise ValueError("Archived selection control changed")
        inputs.extend(files)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "plan.json", dict(schema=SCHEMA, init=str(init), train=stow["train"], calibration=stow["calibration"],
         source_selection=stow["source_selection"], live=cases, seed=709, steps=args.steps, lr=3e-5, weight=.45,
         margin=.60, inputs={str(p.resolve()): file_hash(p) for p in inputs},
         scope="Only old complete demonstrations train the network. Archive replay is post-hoc development evidence, not new closed-loop trials."))
    print(json.dumps(dict(episodes=len(stow["train"]), archives=len(cases), trees=sorted({r["tree"] for r in cases}))), flush=True)


def transition_loss(policy, batch, targets, margin):
    images, masks = policy.prepare_images(batch)
    args = (images, masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK],
            policy.prepare_state(batch), policy.prepare_action(batch))
    net, action = policy.model, args[-1]
    noise, time = net.sample_noise(action.shape, action.device), net.sample_time(len(action), action.device)
    noise[1] = noise[0]
    # Exactly shared pure noise: the correct phase is not encoded in a partly revealed action.
    time[:2] = 1.
    output = []
    hook = net.action_out_proj.register_forward_hook(lambda _, inputs, values: output.append(values))
    try:
        flow = net(*args, noise=noise, time=time)[:, :, :len(Action)].mean()
    finally:
        hook.remove()
    velocity, = output
    decoded = (noise[:2, 0, :len(Action)]-velocity[:2, 0, :len(Action)]).float()
    good = decoded.gather(1, targets[:2, None]).squeeze(1)
    rival = decoded.masked_fill(F.one_hot(targets[:2], len(Action)).bool(), float("-inf")).amax(dim=1)
    boundary = F.softplus(5.*(margin-(good-rival))).mean()/5.
    return flow, boundary


def fit_variant(model, mode, demos, plan):
    seed = plan["seed"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.weights.values(), lr=plan["lr"], fused=model.device.type == "cuda")
    images, state, actions = [np.concatenate([e[i] for e in demos]) for i in range(3)]
    text = [s for e in demos for s in e[3]]
    pool = [np.flatnonzero(actions == a) for a in Action]
    pairs, offset = [[], []], 0
    for _, x, y, _ in demos:
        for i, edge in enumerate(episode_edges(y, x)):
            pairs[i].append(tuple(j+offset for j in edge))
        offset += len(y)
    sel = np.flatnonzero(np.isin(actions, (Action.SELECT_LEFT, Action.SELECT_RIGHT)))
    history, boundary, all_flow = [], [], []
    model.policy.train()
    for step in range(plan["steps"]):
        rows = [rng.choice(pool[(4*step+i) % len(Action)]) for i in range(4)]
        kind = step % 4
        if kind < 2:
            rows[:2] = pairs[kind][rng.integers(len(pairs[kind]))]
        if kind == 2:
            rows[:2] = [rng.choice(sel)]*2
        x = state[rows].copy()
        if kind == 2:
            x[1, -2] = rng.uniform(0., 2.5)
        data = model.batch(images[rows], x, [text[i] for i in rows])
        y = torch.as_tensor(actions[rows], device=model.device, dtype=torch.long)
        data[ACTION] = F.one_hot(y, len(Action)).float().unsqueeze(1)*2.-1.
        optimizer.zero_grad(set_to_none=True)
        with model.autocast():
            flow, pair = (transition_loss(model.policy, data, y, plan["margin"]) if kind < 2 else
                          flow_losses(model.policy, data, kind == 2))
            loss = flow+plan["weight"]*pair if mode == "phase_contrast" and kind < 2 else flow
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite phase training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.weights.values(), 5.)
        optimizer.step()
        all_flow.append(float(flow.detach()))
        if kind < 2:
            boundary.append(float(pair.detach()))
        if (step+1) % 40 == 0:
            entry = dict(step=step+1, flow=float(np.mean(all_flow)), boundary=float(np.mean(boundary)))
            history.append(entry)
            print(json.dumps(dict(mode=mode, **entry)), flush=True)
            boundary, all_flow = [], []
    model.policy.eval()
    return history


def evaluate_live(model, archives):
    rows, totals = [], defaultdict(lambda: [0, 0])
    for case in archives:
        for step in case["steps"]:
            with np.load(step["input"], allow_pickle=False) as frame:
                image, state, text = frame["views"], frame["state"], str(frame["instruction"].item())
            if image.shape != VIEW_SHAPE or state.shape != (STATE_DIMS[RESEARCH_SCHEMA],):
                raise ValueError("Unexpected live input shape")
            scores, = model.scores(image[None], state[None], [text])
            pred, margin = verdict(scores, len(Action))
            passed = pred in step["expected"] and margin >= MIN_MARGIN
            totals[step["phase"]][0] += int(passed)
            totals[step["phase"]][1] += 1
            rows.append(dict(**step, run=case["run"], tree=case["tree"], action=Action(pred).name,
                             accepted=margin >= MIN_MARGIN, margin=margin, passed=passed, scores=scores.tolist()))
    return dict(totals=dict(totals), steps=rows)


def run(args):
    path = args.output / "plan.json"
    plan = read(path)
    if plan["schema"] != SCHEMA or any(file_hash(Path(p)) != sha for p, sha in plan["inputs"].items()):
        raise ValueError("Frozen phase adaptation inputs have changed")
    train = [read_episode(Path(p), RESEARCH_SCHEMA, True) for p in plan["train"]]
    calibration = [(Path(p), read_episode(Path(p), RESEARCH_SCHEMA, True)) for p in plan["calibration"]]
    selection = [(r, archive_pair(Path(r["path"]))[0]) for r in plan["source_selection"]]
    torch.set_num_threads(2)
    model = model_for(args.device, RESEARCH_SCHEMA)
    init, comparison = Path(plan["init"]), {}
    meta = task_adapter_metadata(init)
    for mode in MODES:
        folder = args.output / mode
        folder.mkdir(exist_ok=False)
        model.restore(init)
        adapter, history = init, None
        if mode != "prior":
            history = fit_variant(model, mode, train, plan)
            adapter = folder / "candidate_task.safetensors"
            save_file({k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k, v in model.weights.items()},
                      adapter, metadata=dict(base_revision=BASE_REVISION, view_schema=RESEARCH_SCHEMA,
                                              supports_annotated_target=meta["supports_annotated_target"]))
            model.restore(adapter)
        with torch.no_grad():
            regular = evaluate(model, calibration)
            selected = selection_report(model, selection)
            actual = evaluate_live(model, plan["live"])
        metrics = dict(sha256=file_hash(adapter), calibration=[sum(r[k] for r in regular) for k in ("correct", "total")],
                       selection=selected["counts"], accepted_guard_actions=actual["totals"])
        save(folder / "evaluation.json", dict(**metrics, history=history, calibration_steps=regular,
                                               selection_records=selected["pairs"], recorded_phase_steps=actual["steps"]))
        comparison[mode] = metrics
        print(json.dumps(dict(mode=mode, **metrics)), flush=True)
    save(args.output / "summary.json", dict(plan_sha256=file_hash(path), comparison=comparison))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    for name, fn in (("freeze", freeze), ("fit", run)):
        sub = cmds.add_parser(name)
        sub.set_defaults(fn=fn)
        sub.add_argument("--output", required=True, type=Path)
        if name == "freeze":
            sub.add_argument("--stow", required=True, type=Path)
            sub.add_argument("--catalogue", required=True, type=Path)
            sub.add_argument("--archive", required=True, action="append", type=Path)
            sub.add_argument("--steps", default=240, type=int, choices=range(40, 481, 40))
        else:
            sub.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
