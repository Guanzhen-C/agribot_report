"""Calibrate a vision-conditioned ranker for exact, unchanged native VLA prefixes."""

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.torch import save_file
from scipy.spatial.transform import Rotation
import torch
from torch import nn
from torch.nn import functional as F

from .continuous_chunk import EXECUTE_STEPS, MAX_GAP_M, MAX_STEP_M, MAX_STEP_RAD
from .continuous_joint_observation import JointLayout, TCP_AND_JOINTS
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save
from .record_sampled_pinch_preferences import CALIBRATION_TREES, SCHEMA as DATA_SCHEMA
from .wrist_conditioned_native_actor import WristConditionedNativeVLA, as_optical


SCHEMA = "vision-conditioned-physical-native-prefix-order-v1"
VISUAL_WIDTH = 46
RIGID_WIDTH = 16
PREFIX_WIDTH = 28
SEED = 65604


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(VISUAL_WIDTH+RIGID_WIDTH, 24), nn.LayerNorm(24), nn.Tanh(), nn.Linear(24, 16))
        self.candidate = nn.Sequential(nn.Linear(PREFIX_WIDTH, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh())
        self.base = nn.Linear(16, 1)
        self.register_buffer("mean", torch.zeros(VISUAL_WIDTH+RIGID_WIDTH))
        self.register_buffer("scale", torch.ones(VISUAL_WIDTH+RIGID_WIDTH))

    def forward(self, state, actions):
        features = self.candidate(actions)
        context = self.context(((state-self.mean)/self.scale).clamp(-5., 5.))
        values = (features*context[:, None]).sum(dim=-1)*.25
        return self.base(features).squeeze(-1) + values


@torch.inference_mode()
def context_features(actor, images, state):
    device = actor.actor.device
    out = []
    for image, feedback in zip(np.array_split(images, max(1, (len(images)+7)//8)),
                               np.array_split(state, max(1, (len(state)+7)//8)), strict=True):
        wrist = torch.from_numpy(as_optical(image)).to(device).float()/127.5-1.
        activation = actor.wrist_optics.feature(actor.wrist_optics.image(wrist))
        clarity = actor.wrist_optics.readiness(activation).tanh()
        rgb = torch.from_numpy(np.ascontiguousarray(image[:, 1])).to(device).float()/127.5-1.
        lens = torch.ones(len(image), dtype=torch.int64, device=device)
        panorama = actor.image_only.readout(actor.image_only.map(rgb, lens))
        vision = torch.cat([activation, clarity, panorama], dim=-1).cpu().numpy()
        joints = feedback[:, 8:]
        body = np.concatenate((feedback[:, :3]/.6, feedback[:, 7:8]/MAX_GAP_M,
                               np.sin(joints), np.cos(joints)), axis=1)
        out.append(np.concatenate([vision, body], axis=1))
    result = np.concatenate(out, axis=0).astype(np.float32)
    if result.shape != (len(images), VISUAL_WIDTH+RIGID_WIDTH):
        raise ValueError("Only dimensions present in the original causal VLA observations are allowed")
    return result


def action_features(state, actions):
    if actions.ndim != 4 or actions.shape[-2:] != (EXECUTE_STEPS, 7):
        raise ValueError("Only the original seven-channel executable prefix can be ranked")
    rows = []
    for measured, bank in zip(state, actions, strict=True):
        initial = Rotation.from_quat(measured[3:7]).inv()
        local = lambda x: initial.apply(x.reshape(-1, 3)).reshape(*x.shape)
        rows.append(np.concatenate((local(np.cumsum(bank[..., :3], axis=1))/MAX_STEP_M,
             local(np.cumsum(bank[..., 3:6], axis=1))/MAX_STEP_RAD,
             (bank[..., 6:]-measured[7])/MAX_GAP_M), axis=-1).reshape(len(bank), -1))
    return np.stack(rows).astype(np.float32)


def consensus(bank):
    # All annotated candidates have the same four-step length. Keep the native tie order.
    joint = np.concatenate((np.cumsum(bank[..., :3], axis=1)/MAX_STEP_M,
                            .6*np.cumsum(bank[..., 3:6], axis=1)/MAX_STEP_RAD,
                            .2*bank[..., 6:]/MAX_GAP_M), axis=-1).reshape(len(bank), -1)
    spread = np.median(np.linalg.norm(joint[:, None]-joint[None], axis=-1), axis=1)
    return int(np.argmin(spread))


def fit_ranker(x, action, scores, train, use_images):
    torch.manual_seed(SEED)
    model = Ranker()
    x, action = (torch.tensor(v, dtype=torch.float32) for v in (x, action))
    if not use_images:
        x = x.clone()
        x[:, :VISUAL_WIDTH] = 0.
    train = np.flatnonzero(train)
    model.mean.copy_(x[train].mean(dim=0))
    model.scale.copy_(x[train].std(dim=0).clamp_min(.035))
    target = torch.tensor(scores, dtype=torch.float32)
    delta = target[:,:,None]-target[:,None,:]
    masked = delta > .035
    soft_targets = (-(target-target.mean(dim=1,keepdim=True))/.10).softmax(dim=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0022, weight_decay=.024)
    for step in range(280):
        ids = np.random.default_rng(SEED+step).choice(train, min(16,len(train)), replace=False)
        predicted = model(x[ids], action[ids])
        ordered = predicted[:,:,None]-predicted[:,None,:]
        preference = F.softplus(ordered)[masked[ids]].mean()
        loss = .65*preference - .35*(soft_targets[ids]*predicted.log_softmax(dim=1)).sum(dim=1).mean()
        if not bool(torch.isfinite(loss)):
            raise ValueError("Physical action order supervision must be finite")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 3.)
        optimizer.step()
    with torch.no_grad():
        return model.eval(), model(x, action).numpy()


def evaluate(rows, costs, archive, motion, vision):
    selected = np.stack([archive, motion.argmax(axis=1), vision.argmax(axis=1)])
    labels = ("original_consensus", "no_camera_ranker", "vision_ranker")
    truth = costs.min(axis=1)
    results = {}
    for tree in sorted(CALIBRATION_TREES):
        idx = np.array([i for i,r in enumerate(rows) if r["tree"] == tree])
        if not len(idx):
            raise ValueError("A calibration tree must never be replaced by a training frame")
        picked = costs[idx[None], selected[:, idx]]
        errors = (picked-truth[idx]).mean(axis=1)
        results[str(tree)] = dict(frames=len(idx), regret={k:float(v) for k,v in zip(labels,errors,strict=True)})
    errors = [r["regret"] for r in results.values()]
    macro = {k:float(np.mean([r[k] for r in errors])) for k in labels}
    approved = (macro["original_consensus"]-macro["vision_ranker"] >= .015 and
                macro["no_camera_ranker"]-macro["vision_ranker"] >= .008 and
                all(r["vision_ranker"] <= r["original_consensus"]+.025 for r in errors))
    return dict(tree=results, macro_regret=macro, improves_blind_control=approved)


def run(a):
    doc = read(a.dataset)
    rows = doc["rows"]
    if (doc["schema"] != DATA_SCHEMA or
            any((r["tree"] in CALIBRATION_TREES) != (r["split"] == "calibration") for r in rows)):
        raise ValueError("Require the frozen trained-tree enrollment and untouched scorer calibration trees")
    manifest = read(a.manifest)
    trained = {(r["tree"], r["site"]) for r in manifest["rows"] if r["split"] == "train"}
    blocked = {r["tree"] for r in manifest["rows"] if r["split"] != "train"}
    if any(r["tree"] in blocked or (r["tree"],r["site"]) not in trained for r in rows):
        raise ValueError("No VLA-held fruit may be associated with ranking supervision or calibration")
    model = read(a.fit)["results"][TCP_AND_JOINTS]
    weights = Path(model["weights"])
    pinned = doc["inputs"]
    if (pinned.get(str(weights)) != model["weights_sha256"] or
            pinned.get(str(a.urdf)) != model["mounted_urdf_sha256"] or
            any(str(p) not in pinned for p in (a.manifest, Path(doc["arrays"])))):
        raise ValueError("Do not change the VLA, feedback, or original actuators for the ranking comparison")
    pins = pinned | fingerprints([a.dataset, a.fit, a.manifest, Path(__file__)])
    require_hashes(pins)
    with np.load(doc["arrays"], allow_pickle=False) as f:
        images, state, actions, costs = (f[k] for k in ("images","state","tcp_actions","cost"))
    if (costs.shape != actions.shape[:2] or costs.shape[0] != len(rows) or not np.isfinite(costs).all() or
            not np.isfinite(state).all() or not np.isfinite(actions).all()):
        raise ValueError("Preference targets must be paired to the original observation and candidate bank")
    actor = WristConditionedNativeVLA("cpu", JointLayout.from_document(manifest["layout"]), a.urdf)
    actor.restore(weights)
    visual = context_features(actor, images, state)
    del actor
    candidates = action_features(state, actions)
    train = np.array([r["split"]=="train" for r in rows])
    archive = np.array([consensus(bank) for bank in actions])
    _, motion = fit_ranker(visual, candidates, costs, train, use_images=False)
    ranker, vision = fit_ranker(visual, candidates, costs, train, use_images=True)
    report = evaluate(rows, costs, archive, motion, vision)
    require_hashes(pins)
    a.output.mkdir(parents=True, exist_ok=False)
    checkpoint = a.output/"prefix_ranker.safetensors"
    save_file(ranker.state_dict(), str(checkpoint), metadata={"schema":SCHEMA})
    save(a.output/"calibration.json", dict(report | dict(schema=SCHEMA, ranker=str(checkpoint),
         original_consensus_indices=archive.tolist(),
         inputs=pins | fingerprints([checkpoint]), vla_weights_sha256=model["weights_sha256"],
         scope="Counterfactual within-bank trajectory preference, not proof of collision safety or harvesting.")))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "manifest", "urdf", "fit", "output"):
        p.add_argument("--"+key, type=lambda s: Path(s).resolve(), required=True)
    torch.set_num_threads(2)
    run(p.parse_args())
