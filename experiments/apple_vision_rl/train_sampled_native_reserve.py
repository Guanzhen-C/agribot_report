"""Supervise safe wrist motion on the VLA's own sampled action sequence."""

import argparse
from collections import defaultdict
import inspect
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import train_native_joint4_reserve as joint4
from .continuous_chunk import EXECUTE_STEPS, HORIZON
from .fit_continuous_launch_balance import PROMPT
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read
from .train_native_wrist_reserve import WRIST_SCHEMA


SCHEMA = "native-free-sampled-physical-reserve-v1"
GRADIENT_STEPS = 2


def sampled_actions(model, images, state, text, generator, *, gradient_steps=GRADIENT_STEPS):
    policy, core = model.policy, model.policy.model
    if (policy.config.adapt_to_pi_aloha or core._rtc_enabled() or
            not 1 <= gradient_steps <= core.config.num_steps):
        raise ValueError("Require the same original seven-channel native Euler sampler")
    batch = model.batch(images, state, text)
    if set(batch) & set(policy._queues):
        raise ValueError("Use measured inputs directly rather than rollout buffers during training")
    noise = torch.randn((len(images), HORIZON, policy.config.max_action_dim),
                        generator=generator).to(model.actor.device)
    denoise = core.denoise_step
    calls = 0

    def truncated(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls <= core.config.num_steps-gradient_steps:
            with torch.no_grad():
                return denoise(*args, **kwargs)
        return denoise(*args, **kwargs)

    was_training = policy.training
    policy.eval()
    try:
        # Only the backward pass is shortened. The full installed native solver supplies the actions.
        with patch.object(core, "denoise_step", truncated), model.condition(images), model.actor.autocast():
            result = policy._get_action_chunk(policy._prepare_batch(batch), noise=noise).float()
    finally:
        policy.train(was_training)
    if calls != core.config.num_steps or result.shape != (len(images), HORIZON, 7):
        raise RuntimeError("Native sampler execution or action layout differs from deployment")
    return result


def signed_sixth_examples(a):
    evidence = read(a.wrist)
    manifest = a.data/"manifest.json"
    arrays = Path(evidence["arrays"])
    pins = evidence["inputs"]
    if (evidence["schema"] != WRIST_SCHEMA or any(str(p) not in pins for p in (arrays, manifest, a.urdf)) or
            len(evidence["additional_physical_trees"]) < 2):
        raise ValueError("Require signed original sixth-axis recoveries from multiple training trees")
    pins = pins | fingerprints([a.wrist, Path(__file__)])
    require_hashes(pins)
    rows = read(manifest)["rows"]
    allowed = {(r["tree"], r["site"]) for r in rows if r["split"] == "train"}
    held = {r["tree"] for r in rows if r["split"] != "train"}
    groups = defaultdict(list)
    for i, row in enumerate(evidence["rows"]):
        key = row["tree"], row["site"]
        if key not in allowed or key[0] in held:
            raise ValueError("The sixth-axis correction set must exclude held orchard trees")
        groups[key[0]].append(i)
    with np.load(arrays, allow_pickle=False) as f:
        x, s, y = (f[k] for k in ("images", "state", "actions"))
    n = len(evidence["rows"])
    if (len(groups) < 2 or x.dtype != np.uint8 or
            (x.shape, s.shape, y.shape) != ((n,2,3,256,256), (n,14), (n,HORIZON,7))):
        raise ValueError("Need signed image, measured state and action tuples from several trees")
    return x, s, y, groups, pins


def correction_loss(state, sampled, demonstrated, arm, axis):
    ref = torch.as_tensor(demonstrated, dtype=torch.float32, device=sampled.device)
    current = torch.as_tensor(state[:, 8+axis], dtype=torch.float32, device=sampled.device)
    channels = list(range(7))
    channels[5], channels[axis] = channels[axis], channels[5]
    margin = joint4.wrist.reserve_loss(current, sampled[..., channels], ref[..., channels],
                                      arm.low[axis], arm.high[axis], float(arm.rate[axis]))
    tracking = F.smooth_l1_loss(sampled[:, :EXECUTE_STEPS, axis], ref[:, :EXECUTE_STEPS, axis], beta=.15)
    remaining = [k for k in range(7) if k != axis]
    shape = F.smooth_l1_loss(sampled[..., remaining], ref[..., remaining], beta=.18)
    return .55*margin + .85*tracking + .20*shape


def run(a):
    datasets = {3: joint4.examples(a), 5: signed_sixth_examples(a)}
    pins = {}
    for _, _, _, _, witness in datasets.values():
        if any(pins[k] != witness[k] for k in pins.keys() & witness.keys()):
            raise ValueError("Do not mix correction banks from different robot or data revisions")
        pins |= witness
    stock = joint4.wrist.base.full
    previous, save = stock.wrist_flow, stock.save
    rng = np.random.default_rng(63819)
    noise = torch.Generator().manual_seed(63820)
    step = 0
    updates = {3: 0, 5: 0}

    def learn(model, arm, images, states, text, teacher):
        nonlocal step
        standard, current = previous(model, arm, images, states, text, teacher)
        step += 1
        if step % 6 not in (1, 4):
            return standard, current
        axis = 3 if step % 6 == 1 else 5
        x, s, y, groups, _ = datasets[axis]
        selected = rng.choice(sorted(groups), 2, replace=False)
        ix = [rng.choice(groups[t]) for t in selected]
        sampled = sampled_actions(model, x[ix], s[ix], [PROMPT]*len(ix), noise)
        extra = correction_loss(s[ix], sampled, y[ix], arm, axis)
        updates[axis] += 1
        if updates[axis] == 1 or updates[axis] % 12 == 0:
            print(json.dumps(dict(step=step, free_sample_joint=axis+1, loss=float(extra.detach()))), flush=True)
        return standard + .72*extra, current

    def signed(path, doc):
        if path.name == "protocol.json":
            from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
            pins.update(fingerprints([Path(inspect.getfile(SmolVLAPolicy))]))
            doc |= dict(inputs=doc["inputs"] | pins, native_free_sample_correction=SCHEMA,
                        gradient_euler_steps=GRADIENT_STEPS, inference_unchanged=True)
        elif path.name == "fit.json":
            require_hashes(pins)
            if any(v == 0 for v in updates.values()):
                raise ValueError("Both axes require actual free-sampled supervision")
            doc["results"][stock.TCP_AND_JOINTS] |= dict(native_free_sample_correction=SCHEMA,
                                                        free_sample_updates={k+1: v for k, v in updates.items()})
        return save(path, doc)

    with patch.object(stock, "wrist_flow", learn), patch.object(stock, "save", signed):
        joint4.wrist.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "labels", "fit", "branch", "shift-evidence", "urdf", "wrist", "axis",
              "joint4", "local-pinch", "continuation", "output"):
        p.add_argument("--"+k, type=lambda v: Path(v).resolve(), required=True)
    p.add_argument("--visited", type=lambda v: Path(v).resolve(), action="append", required=True)
    p.add_argument("--steps", type=int, default=288)
    p.add_argument("--lr", type=float, default=8.e-6)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    if a.steps < 6 or a.lr <= 0.:
        p.error("Use a training schedule that updates both axes")
    torch.set_num_threads(2)
    run(a)
