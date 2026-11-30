"""Fit the target-aligned continuous VLA on the same original-orchard split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .continuous_dataset import sha256
from .continuous_goal_frame import GOAL_FRAME, GoalFrameSmolVLA
from .continuous_joint_actor import JointStateSmolVLA
from .continuous_joint_observation import TCP_AND_JOINTS, JointLayout, contract
from .fit_continuous_visual_prior import fit_batch, sample, scores, source
from .retimed_continuous_study import read, verify, write


def run(a):
    registered = read(a.protocol)
    cue = read(a.visual)["results"][TCP_AND_JOINTS]
    base = read(a.start)["results"][TCP_AND_JOINTS]
    layout = JointLayout.from_document(registered["layout"])
    inventory = {r["site"]: r["tree"] for r in read(a.inventory)["rows"]}
    pins = {x["weights"]: x["weights_sha256"] for x in (cue, base)}
    pins |= {str(p): sha256(p) for p in (a.protocol, a.visual, a.start, a.inventory, Path(__file__).resolve(),
             Path(__file__).resolve().with_name("continuous_goal_frame.py"))}
    held = set(registered["held_trees"])
    forbidden = set(registered["route_validation_trees"]) | {114}

    def cohort(paths, test):
        cases = []
        for path in paths:
            data, source_pins = source(path, inventory)
            if (data["tree"] in held) != test or data["tree"] in forbidden:
                raise ValueError("A withheld tree cannot enter the optimizer")
            pins.update(source_pins)
            cases.append(data)
        return cases

    train = cohort(sorted({*map(Path, registered["train_picks"]), *a.add}), False)
    test = cohort(map(Path, registered["held_picks"]), True)
    verify(pins)
    a.output.mkdir(parents=True, exist_ok=False)
    ticket = a.output / "protocol.json"
    write(ticket, dict(inputs=pins, train=[t["verified"] for t in train], test=[t["verified"] for t in test],
        held_trees=sorted(held), steps=a.steps, warmup=a.warmup, actor=GOAL_FRAME,
        scope="All commands learned. Runtime target position is inferred from the two actual camera images."))
    torch.manual_seed(39047)
    model = GoalFrameSmolVLA("cuda", layout, TCP_AND_JOINTS)
    model.initialize_visual(Path(cue["weights"]))
    JointStateSmolVLA.restore(model, Path(base["weights"]))
    projection = model.policy.model.state_proj.weight
    with torch.no_grad():
        projection[:, 13:16].zero_()
    actor = [p for p in model.actor.weights.values() if p is not projection]
    solver = torch.optim.AdamW([dict(params=model.prior.parameters(), lr=3.e-4),
        dict(params=actor, lr=4.e-5), dict(params=[projection], lr=2.5e-4)])
    recent = []
    for step, batch in enumerate(sample(train, a.steps+a.warmup, 4), 1):
        model.policy.train()
        solver.zero_grad(set_to_none=True)
        loss = model.training_loss(*fit_batch(batch), flow=step > a.warmup)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Nonfinite target-aligned objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([*actor, projection, *model.prior.parameters()], 5., error_if_nonfinite=True)
        solver.step()
        recent.append(loss.item())
        if step % 100 == 0:
            print(json.dumps(dict(step=step, loss=float(np.mean(recent)))), flush=True)
            recent.clear()
    del solver, loss
    if not bool(torch.count_nonzero(projection[:, 13:16])):
        raise RuntimeError("The predicted goal did not reach the native action token")
    path = a.output / "target_frame.safetensors"
    model.checkpoint(path)
    model.restore(path)
    stats = scores(model, test)
    verify(pins)
    entry = dict(weights=str(path), weights_sha256=sha256(path), input_contract=contract(layout, TCP_AND_JOINTS), prior=GOAL_FRAME)
    write(a.output / "comparison.json", dict(results={TCP_AND_JOINTS: entry}, metrics=stats,
        pins={str(ticket): sha256(ticket)}, scope="Offline only, actual physical pickup requires a closed-loop trial."))
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "visual", "start", "inventory", "output"):
        p.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--add", type=lambda s: Path(s).resolve(), action="append", default=[])
    p.add_argument("--steps", type=int, default=1250)
    p.add_argument("--warmup", type=int, default=450)
    torch.set_num_threads(2)
    run(p.parse_args())
