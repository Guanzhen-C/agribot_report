"""Train the original VLA to continue observed closures within each executable prefix."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import train_native_local_pinch_contrasts as baseline
from .continuous_chunk import EXECUTE_STEPS, HORIZON
from .continuous_smolvla import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from .export_native_close_continuation import SCHEMA
from .fit_continuous_launch_balance import PROMPT
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read


full = baseline.pinch.full


def load_bank(a):
    doc = read(a.continuation)
    manifest = a.data/"manifest.json"
    pins = doc["inputs"] | fingerprints([a.continuation, Path(__file__)])
    require_hashes(pins)
    if doc["schema"] != SCHEMA or any(str(p) not in pins for p in (manifest, a.urdf)):
        raise ValueError("Use the physical closure dataset from the same plant and training split")
    registered = read(manifest)["rows"]
    held = {r["tree"] for r in registered if r["split"] != "train"}
    train = {(r["tree"], r["site"]) for r in registered if r["split"] == "train"}
    groups = defaultdict(list)
    for i, r in enumerate(doc["rows"]):
        if r["tree"] in held or (r["tree"], r["site"]) not in train:
            raise ValueError("A held tree cannot supervise continued closure")
        groups[r["tree"]].append(i)
    arrays = Path(doc["arrays"])
    if str(arrays) not in pins or len(groups) < 3:
        raise ValueError("Need signed continuation examples from at least three original trees")
    with np.load(arrays, allow_pickle=False) as f:
        rgb, state, target = (f[k] for k in ("images", "state", "actions"))
    n = len(doc["rows"])
    if (rgb.shape, state.shape, target.shape) != ((n,2,3,256,256), (n,14), (n,HORIZON,7)):
        raise ValueError("Wrong sampled state or trajectory layout")
    return rgb, state, target, groups, pins


def closure_tracking(proposed, demonstrated):
    # A small minimum late in the horizon cannot cover for a stalled four-step prefix.
    got, target = (x[:, :EXECUTE_STEPS, 6] for x in (proposed, demonstrated))
    tracking = F.smooth_l1_loss(got, target, beta=.12)
    endpoint = F.smooth_l1_loss(got[:, -1], target[:, -1], beta=.12)
    return .65*tracking + .35*endpoint


def flow(model, rgb, state, labels):
    packet = model.batch(rgb, state, [PROMPT]*len(rgb))
    packet[ACTION] = torch.from_numpy(labels).to(model.actor.device)
    policy, core = model.policy, model.policy.model
    teacher = policy.prepare_action(packet)
    noise = core.sample_noise(teacher.shape, teacher.device)
    t = .92 + .075*torch.rand(len(rgb), device=teacher.device)
    velocity = []
    hook = core.action_out_proj.register_forward_hook(lambda _m, _a, v: velocity.append(v))
    try:
        with model.condition(rgb), model.actor.autocast():
            views, masks = policy.prepare_images(packet)
            loss = core(views, masks, packet[OBS_LANGUAGE_TOKENS], packet[OBS_LANGUAGE_ATTENTION_MASK],
                        policy.prepare_state(packet), teacher, noise=noise, time=t)
    finally:
        hook.remove()
    if len(velocity) != 1 or velocity[0].shape != teacher.shape:
        raise RuntimeError("The original seven-channel flow head must provide the continued close")
    target = teacher[..., :7]
    clean = target + t[:, None, None]*(noise[..., :7] - target - velocity[0][..., :7].float())
    grasp = closure_tracking(clean, target)
    return .46*loss[..., :7].float().mean() + .55*grasp, grasp


def run(a):
    rgb, state, target, groups, pins = load_bank(a)
    trees = sorted(groups)
    random = np.random.default_rng(60807)
    previous, save = full.wrist_flow, full.save
    step, updates = 0, 0

    def augmented(model, arm, images, position, text, actions):
        nonlocal step, updates
        value, reserve = previous(model, arm, images, position, text, actions)
        step += 1
        if step % 8 != 0:
            return value, reserve
        selected = random.choice(trees, size=2, replace=False)
        i = [random.choice(groups[tree]) for tree in selected]
        extra, jaw = flow(model, rgb[i], state[i], target[i])
        updates += 1
        if updates == 1 or updates % 8 == 0:
            print(json.dumps(dict(continuation_step=step, trajectory_jaw_loss=float(jaw.detach()))), flush=True)
        return value + .50*extra, reserve

    def signed(path, doc):
        if path.name == "protocol.json":
            doc |= dict(close_continuation=SCHEMA, training_close_continuation_trees=trees,
                        inputs=doc["inputs"] | pins, runtime_policy_and_guards_unchanged=True)
        elif path.name == "fit.json":
            require_hashes(pins)
            doc["results"][full.TCP_AND_JOINTS] |= dict(close_continuation_updates=updates)
        return save(path, doc)

    with patch.object(full, "wrist_flow", augmented), patch.object(full, "save", signed):
        baseline.run(a)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "labels", "fit", "branch", "shift-evidence", "urdf", "wrist", "axis",
                "local-pinch", "continuation", "output"):
        parser.add_argument("--"+key, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--visited", type=lambda s: Path(s).resolve(), action="append", required=True)
    parser.add_argument("--steps", type=int, default=288)
    parser.add_argument("--lr", type=float, default=5.e-6)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = parser.parse_args()
    if a.steps < 1 or a.lr <= 0.:
        parser.error("Use a positive optimization schedule")
    torch.set_num_threads(2)
    run(a)
