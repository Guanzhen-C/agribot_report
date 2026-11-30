"""Official SmolVLA flow matching on Lite6 Cartesian action chunks, not phase labels."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from .continuous_chunk import (ACTION_DIM, EXECUTE_STEPS, HORIZON, SCHEMA, check_horizon, denormalize_actions,
                               normalize_actions, observation_state)


# The archived policy module remains pinned by the phase-policy trials.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vla_policy import ACTION, BACKBONE, BASE, BASE_REVISION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, Lite6VLA


VIEW_SHAPE = (2, 3, 256, 256)
GOAL_SCHEMA = "parked_body_rgbd_apple_center_v1"


class ContinuousSmolVLA:
    def __init__(self, device, horizon=HORIZON, base=BASE, backbone=BACKBONE, *, goal_conditioned=False):
        check_horizon(horizon)
        self.horizon = horizon
        self.goal_conditioned = goal_conditioned
        self.actor = Lite6VLA(base, backbone, device, state_dim=ACTION_DIM + 3 * goal_conditioned, action_dim=ACTION_DIM,
                              view_shape=VIEW_SHAPE, view_schema=SCHEMA)
        self.policy = self.actor.policy
        if self.policy.config is not self.policy.model.config:
            raise RuntimeError("Installed LeRobot SmolVLA does not share the model and policy config")
        self.policy.config.chunk_size = self.policy.config.n_action_steps = horizon
        self.policy.reset()

    def batch(self, images, pose, instructions):
        images, pose = np.asarray(images), np.asarray(pose)
        if (images.dtype != np.uint8 or images.shape != (len(instructions), *VIEW_SHAPE)
                or pose.shape != (len(instructions), 8 + 3 * self.goal_conditioned)
                or not np.isfinite(pose).all()
                or any(not isinstance(s, str) or not s.strip() for s in instructions)):
            raise ValueError("Expected two RGB views, the measured TCP and a language instruction per item")
        state = observation_state(pose[:, :8])
        if self.goal_conditioned:
            state = np.column_stack((state, (pose[:, 8:] - pose[:, :3]) / .50))
        return self.actor.batch(images, state, instructions)

    def train_loss(self, images, pose, instructions, actions):
        data = self.batch(images, pose, instructions)
        encoded = normalize_actions(actions)
        if encoded.shape != (len(images), self.horizon, ACTION_DIM):
            raise ValueError("Continuous teacher actions must match the configured horizon")
        data[ACTION] = torch.from_numpy(encoded).to(self.actor.device)
        p = self.policy
        with self.actor.autocast():
            camera, camera_mask = p.prepare_images(data)
            error = p.model(camera, camera_mask, data[OBS_LANGUAGE_TOKENS], data[OBS_LANGUAGE_ATTENTION_MASK],
                            p.prepare_state(data), p.prepare_action(data))
        # Do not score the unused action dimensions from the base model's representation.
        error = error[:, :, :ACTION_DIM].float()
        if self.goal_conditioned:
            return (error.mean() + 2 * error[:, :EXECUTE_STEPS].mean()) / 3
        return error.mean()

    def predict(self, images, pose, instructions, *, generator=None):
        batch = self.batch(images, pose, instructions)
        noise = None
        if generator is not None:
            noise = torch.randn((len(images), self.horizon, self.policy.config.max_action_dim),
                                generator=generator).to(self.actor.device)
        with self.actor.autocast():
            result = self.policy.predict_action_chunk(batch, noise=noise)
        result = result.float().cpu().numpy()
        if result.shape != (len(images), self.horizon, ACTION_DIM):
            raise RuntimeError(f"Invalid SmolVLA action shape {result.shape}")
        return denormalize_actions(result)

    def checkpoint(self, output):
        weights = {name: value.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                   for name, value in self.actor.weights.items()}
        meta = {"base_revision": BASE_REVISION, "schema": SCHEMA,
                "horizon": str(self.horizon), "view_order": "wrist,overview"}
        if self.goal_conditioned:
            meta["goal"] = GOAL_SCHEMA
        save_file(weights, output, metadata=meta)

    def restore(self, path, *, initialize_goal=False):
        with safe_open(path, framework="pt") as file:
            meta = file.metadata() or {}
        if (meta.get("schema"), meta.get("base_revision"), meta.get("horizon"), meta.get("view_order")) != (
                SCHEMA, BASE_REVISION, str(self.horizon), "wrist,overview"):
            raise ValueError("Incompatible Cartesian action checkpoint")
        if initialize_goal and not self.goal_conditioned:
            raise ValueError("Goal initialization requires the goal-conditioned actor")
        expected_goal = GOAL_SCHEMA if self.goal_conditioned and not initialize_goal else None
        if meta.get("goal") != expected_goal:
            raise ValueError("The checkpoint uses a different observation contract")
        values = load_file(path, device=str(self.actor.device))
        if values.keys() != self.actor.weights.keys():
            raise ValueError("Checkpoint does not match the official SmolVLA action expert")
        with torch.no_grad():
            for name, target in self.actor.weights.items():
                target.copy_(values[name])
            if initialize_goal:
                self.policy.model.state_proj.weight[:, ACTION_DIM:ACTION_DIM + 3].zero_()


def smoke(args):
    """Check actual CUDA flow forward, backward and sampling without claiming a trained policy."""
    model = ContinuousSmolVLA(args.device, args.horizon)
    rng = np.random.default_rng(23)
    images = rng.integers(0, 256, (1, *VIEW_SHAPE), dtype=np.uint8)
    pose = np.array([[.30, .10, .42, 0., 0., 0., 1., .0178]])
    instruction = ["Pick the apple by its stem and put it in the tray."]
    actions = np.zeros((1, args.horizon, ACTION_DIM), dtype=np.float32)
    actions[0, :, 0], actions[0, :, 6] = .006, np.linspace(.0178, .005, args.horizon)
    model.policy.train()
    started = time.monotonic()
    loss = model.train_loss(images, pose, instruction, actions)
    loss.backward()
    gradients = [p.grad for p in model.actor.weights.values() if p.grad is not None]
    nonzero = sum(bool(torch.count_nonzero(g)) for g in gradients)
    if not bool(torch.isfinite(loss)) or not nonzero or not all(bool(torch.isfinite(g).all()) for g in gradients):
        raise RuntimeError("The flow matching expert did not produce finite, nonzero gradients")
    training_ms = (time.monotonic() - started) * 1000
    started = time.monotonic()
    pred = model.predict(images, pose, instruction, generator=torch.Generator().manual_seed(2026))
    print(json.dumps(dict(schema=SCHEMA, scope="synthetic interface test only; no training or rollout claim",
                          shape=pred.shape, finite=bool(np.isfinite(pred).all()), loss=loss.item(),
                          tensors_with_gradients=nonzero, training_ms=round(training_ms, 1),
                          sample_ms=round((time.monotonic()-started)*1000, 1), device=args.device)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--horizon", default=HORIZON, type=int)
    args = parser.parse_args()
    torch.manual_seed(37)
    torch.set_num_threads(2)
    smoke(args)
