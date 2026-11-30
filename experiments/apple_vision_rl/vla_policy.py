"""Adapt the official SmolVLA action expert to the Lite6 wrist alignment task."""

import argparse
import base64
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

from vla_wire import INSTRUCTION, VIEW_SCHEMA, VIEW_SHAPE, views


ROOT = Path(__file__).resolve().parents[2]
HUB = ROOT / ".local/apple_vision_rl/vla/hf_cache/hub"
BASE_REVISION = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
BASE_SHA256 = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"
BASE = HUB / "models--lerobot--smolvla_base/snapshots" / BASE_REVISION
BACKBONE = HUB / "models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots/4cde9d208e19519c36917aa170fffc7e381aa0ad"
ACTION_NAMES = ("left_2mm", "right_2mm", "close")
MIN_MARGIN = .12
SEED = 37


class Lite6VLA:
    def __init__(self, base, backbone, device, *, state_dim=2, action_dim=len(ACTION_NAMES),
                 view_shape=VIEW_SHAPE, view_schema=VIEW_SCHEMA):
        self.device = torch.device(device)
        self.view_schema = view_schema
        self.cameras = tuple(f"observation.images.camera{i+1}" for i in range(view_shape[0]))
        config = PreTrainedConfig.from_pretrained(base)
        config.device = "cpu"
        config.vlm_model_name = str(backbone)
        # The released SmolVLA file already contains the vision-language backbone.
        config.load_vlm_weights = False
        config.input_features = {OBS_STATE: PolicyFeature(FeatureType.STATE, (state_dim,)), **{
            key: PolicyFeature(FeatureType.VISUAL, view_shape[1:]) for key in self.cameras}}
        config.output_features = {ACTION: PolicyFeature(FeatureType.ACTION, (action_dim,))}
        config.chunk_size = config.n_action_steps = 1
        config.resize_imgs_with_padding = view_shape[-2:]
        config.num_steps = 8
        weights = base / "model.safetensors"
        with weights.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != BASE_SHA256:
                raise ValueError("The SmolVLA base checkpoint does not match the pinned revision")
        self.policy = SmolVLAPolicy(config)
        # PyTorch checks shapes and names while converting mixed checkpoint dtypes to FP32.
        self.policy.load_state_dict(load_file(weights), strict=True)
        self.policy.to(device).eval()
        self.policy.config.device = str(device)
        self.tokenizer = self.policy.model.vlm_with_expert.processor.tokenizer
        self.weights = {name: param for name, param in self.policy.named_parameters() if param.requires_grad}
        self.noise = torch.randn((1, 1, config.max_action_dim), generator=torch.Generator().manual_seed(SEED))

    def batch(self, images, openings, commands):
        images = torch.from_numpy(np.array(images, copy=True, order="C")).to(self.device, torch.float32) / 255.
        text = self.tokenizer([s.rstrip()+"\n" for s in commands], padding="max_length", truncation=True,
                              max_length=self.policy.config.tokenizer_max_length, return_tensors="pt")
        return {key: images[:, i] for i, key in enumerate(self.cameras)} | {
            OBS_STATE: torch.as_tensor(openings, dtype=torch.float32, device=self.device),
            OBS_LANGUAGE_TOKENS: text.input_ids.to(self.device),
            OBS_LANGUAGE_ATTENTION_MASK: text.attention_mask.to(self.device).bool(),
        }

    def autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16,
                              enabled=self.device.type == "cuda")

    def scores(self, images, openings, commands):
        batch = self.batch(images, openings, commands)
        noise = self.noise.expand(len(images), -1, -1).to(self.device).clone()
        with self.autocast():
            out = self.policy.predict_action_chunk(batch, noise=noise)
        return out[:, 0, :].float().cpu().numpy()

    def restore(self, adapter, *, view_schema=None):
        with safe_open(adapter, framework="pt") as checkpoint:
            meta = checkpoint.metadata() or {}
            if (meta.get("base_revision") != BASE_REVISION or
                    meta.get("view_schema") != (view_schema or self.view_schema)):
                raise ValueError("Invalid base revision or view schema in the Lite6 adapter")
        restored = load_file(adapter, device=str(self.device))
        if restored.keys() != self.weights.keys():
            raise ValueError("Lite6 adapter does not match the SmolVLA action expert")
        with torch.no_grad():
            for name, value in restored.items():
                self.weights[name].copy_(value)


def demonstrations(path):
    data = np.load(path, allow_pickle=False)
    images, labels, offsets = [], [], data["offsets"]
    openings = data["openings"] if "openings" in data else np.ones((len(offsets), 2), np.float32)
    for offset, bilateral, depth in zip(offsets, data["bilateral"], data["depth_m"], strict=True):
        if offset == 0 and not bilateral:
            raise ValueError(f"No measured double stem contact in {path}")
        with Image.open(path.parent / f"wrist_{int(offset):+03d}.png") as image:
            images.append(views(np.asarray(image.convert("RGB")), depth))
        labels.append(2 if bilateral else (0 if offset > 0 else 1))
    return np.stack(images), np.asarray(labels), offsets, openings


def verdict(scores, action_dim=3):
    if scores.shape != (action_dim,) or not np.isfinite(scores).all():
        raise ValueError("SmolVLA returned an invalid action vector")
    indices = np.argsort(scores)
    return int(indices[-1]), float(scores[indices[-1]]-scores[indices[-2]])


def evaluate(model, demo):
    images, labels, offsets, openings = demo
    rows = []
    for i in range(0, len(images), 4):
        batch = images[i:i+4]
        scores = model.scores(batch, openings[i:i+4], [INSTRUCTION]*len(batch))
        for action_scores, label, offset in zip(scores, labels[i:i+4], offsets[i:i+4], strict=True):
            action, margin = verdict(action_scores)
            rows.append(dict(offset_mm=int(offset), expected=int(label), action=action,
                             margin=margin, accepted=margin >= MIN_MARGIN,
                             scores=action_scores.tolist()))
    good = sum(row["action"] == row["expected"] and row["accepted"] for row in rows)
    return good, rows


def train(model, args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    demos = [demonstrations(path) for path in args.train]
    images = np.concatenate([demo[0] for demo in demos])
    labels = np.concatenate([demo[1] for demo in demos])
    openings = np.concatenate([demo[3] for demo in demos])
    if args.holdout.resolve() in {path.resolve() for path in args.train}:
        raise ValueError("Holdout must not be used for training")
    valid = demonstrations(args.holdout)
    rng = np.random.default_rng(SEED)
    indices = [np.flatnonzero(labels == i) for i in range(len(ACTION_NAMES))]
    if any(not len(group) for group in indices):
        raise ValueError("Training requires demonstrations of all three wrist actions")
    optimizer = torch.optim.AdamW(model.weights.values(), lr=args.lr, fused=model.device.type == "cuda")
    history, best = [], -1
    required_offsets = {-8, -6, -4, -2, 0, 2, 4, 6, 8}

    def core_pass(results):
        return required_offsets <= {r["offset_mm"] for r in results
                                    if r["accepted"] and r["action"] == r["expected"]}

    started = time.monotonic()
    for step in range(1, args.steps+1):
        model.policy.train()
        target = (np.arange(args.batch_size) + step) % len(ACTION_NAMES)
        take = [rng.choice(indices[command]) for command in target]
        sample = images[take].copy()
        for i in range(len(sample)):
            if rng.random() < .5:
                sample[i] = sample[i, :, :, :, ::-1]
                target[i] = (1, 0, 2)[target[i]]
            if rng.random() < .25:
                sample[i, 0] = 128
            else:
                sample[i, 0] = np.clip(sample[i, 0]*rng.uniform(.65, 1.3), 0, 255)
        opening = openings[take] * rng.uniform(.98, 1.02, size=(len(sample), 2))
        batch = model.batch(sample, opening, [INSTRUCTION]*len(sample))
        batch[ACTION] = (torch.nn.functional.one_hot(torch.as_tensor(target, device=model.device), 3)
                         .float().unsqueeze(1)*2.-1.)
        optimizer.zero_grad(set_to_none=True)
        with model.autocast():
            p = model.policy
            inp = p.prepare_images(batch)
            loss = p.model(*inp, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK],
                           p.prepare_state(batch), p.prepare_action(batch))[:, :, :3].mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite SmolVLA adaptation loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.weights.values(), 5.)
        optimizer.step()
        if step in (1, args.steps) or step % args.eval_every == 0:
            good, results = evaluate(model, valid)
            train_rechecks = [evaluate(model, demo) for demo in demos] if core_pass(results) else []
            passes = bool(train_rechecks) and all(core_pass(rows) for _, rows in train_rechecks)
            row = dict(step=step, loss=loss.item(), correct_confident=good, total=len(results),
                       wall_seconds=time.monotonic()-started, results=results,
                       training_recheck_correct=[n for n, _ in train_rechecks], core_pass=passes)
            history.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "results"}), flush=True)
            if passes and good > best:
                best = good
                save_file({key: val.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
                           for key, val in model.weights.items()}, output / "lite6_wrist.safetensors",
                          metadata={"base_revision": BASE_REVISION, "view_schema": VIEW_SCHEMA})
            (output / "adaptation.json").write_text(json.dumps(dict(
                method="SmolVLA action-expert imitation adaptation, not reinforcement learning",
                base_revision=BASE_REVISION, view_schema=VIEW_SCHEMA, actions=ACTION_NAMES,
                minimum_margin=MIN_MARGIN,
                train_data=[str(p) for p in args.train], holdout_data=str(args.holdout),
                adapter_holdout_correct=best, history=history), indent=2)+"\n")
            if passes and good == len(results):
                break
    if best < 0:
        raise RuntimeError("SmolVLA did not pass the holdout wrist-action checks; no adapter released")


def serve(args):
    output = sys.stdout

    def respond(value):
        print(json.dumps(value, allow_nan=False), file=output, flush=True)

    with redirect_stdout(sys.stderr):
        model = Lite6VLA(args.base, args.backbone, args.device)
        model.restore(args.adapter)
    respond(dict(ready=True, policy="SmolVLA", base_revision=BASE_REVISION, base_sha256=BASE_SHA256,
                 device=args.device, view_schema=VIEW_SCHEMA,
                 min_margin=MIN_MARGIN))
    for line in sys.stdin:
        try:
            request = json.loads(line)
            images = np.frombuffer(base64.b64decode(request["views"], validate=True), np.uint8).reshape(VIEW_SHAPE)
            opening = np.asarray(request["opening"], dtype=np.float32)
            if opening.shape != (2,) or not np.isfinite(opening).all() or np.any((opening < 0) | (opening > 1.2)):
                raise ValueError("Unexpected measured finger opening")
            instruction = request["instruction"]
            if instruction != INSTRUCTION:
                raise ValueError("This adapter is not validated for that instruction")
            start = time.monotonic()
            with redirect_stdout(sys.stderr):
                scores = model.scores(images[None], opening[None], [instruction])[0]
            action, margin = verdict(scores)
            respond(dict(action=action, margin=margin, scores=scores.tolist(),
                         latency_ms=(time.monotonic()-start)*1000))
        except Exception as error:
            respond(dict(error=str(error)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--backbone", type=Path, default=BACKBONE)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    sub = parser.add_subparsers(dest="mode", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--train", nargs="+", type=Path, required=True)
    fit.add_argument("--holdout", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--steps", type=int, default=300)
    fit.add_argument("--lr", type=float, default=1e-4)
    fit.add_argument("--batch-size", type=int, default=4)
    fit.add_argument("--eval-every", type=int, default=50)
    worker = sub.add_parser("serve")
    worker.add_argument("--adapter", required=True, type=Path)
    args = parser.parse_args()
    if args.mode == "train" and min(args.steps, args.batch_size, args.eval_every) < 1:
        parser.error("Training steps, batch size and evaluation interval must be positive")
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    if args.mode == "train":
        train(Lite6VLA(args.base, args.backbone, args.device), args)
    else:
        serve(args)


if __name__ == "__main__":
    main()
