"""Teach approach and grasp timing on native sampled actions, with no runtime target."""

import argparse
from pathlib import Path
from unittest.mock import patch
import json

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from . import train_native_pinch_axis_harvest as pinch
from . import train_sampled_native_reserve as reserve
from .continuous_chunk import EXECUTE_STEPS
from .fit_continuous_launch_balance import PROMPT
from .native_fk_loss import trajectory_loss
from .paper.approach_capture import fingerprints, require_hashes


SCHEMA = "same-tree-free-sampled-physical-approach-pinch-v1"


def bank(a):
    groups, trees, signed, get = pinch.enroll(a)
    open_group, closed_group = pinch.GROUPS
    chosen = {t: [r for r in groups[open_group][t] if 65. <= r["distance_mm"] <= 205.
                  and r["initial_pinch_deg"] >= 35.] for t in trees}
    chosen = {t: rows for t, rows in chosen.items() if rows}
    if len(chosen) < 5:
        raise ValueError("Require a range of genuinely witnessed approach errors on independent training trees")
    return chosen, groups[closed_group], signed | fingerprints([Path(__file__)]), get


def physical_loss(arm, state, generated, recorded, contact_axes):
    teacher = torch.as_tensor(recorded, dtype=torch.float32, device=generated.device)
    track, progress = trajectory_loss(arm, state[:, 8:], generated, teacher)
    wrist = pinch.axis_cost(arm, state[:, 8:], contact_axes, generated, teacher)
    jaw = pinch.jaw_cost(generated, teacher, state[:, 7])
    prefix = F.smooth_l1_loss(generated[:, :EXECUTE_STEPS], teacher[:, :EXECUTE_STEPS], beta=.15)
    return .42*track + .38*wrist + .58*jaw + .24*prefix, (progress, wrist, jaw)


def same_noise_pair(model, images, state, seed):
    if len(images) != 2:
        raise ValueError("Require one witnessed approach and one witnessed aligned closure")
    return torch.cat([reserve.sampled_actions(model, images[i:i+1], state[i:i+1], [PROMPT],
                        torch.Generator().manual_seed(seed)) for i in range(2)])


def run(a):
    opened, closed, pins, get = bank(a)
    stock = pinch.full
    old, save = stock.wrist_flow, stock.save
    rng = np.random.default_rng(64714)
    calls, updates = 0, 0

    def augmented(model, arm, images, state, text, actions):
        nonlocal calls, updates
        base, current = old(model, arm, images, state, text, actions)
        calls += 1
        if calls % 6 != 0:
            return base, current
        tree = rng.choice(sorted(opened))
        rows = [group[int(rng.integers(len(group)))] for group in (opened[tree], closed[tree])]
        rgb, s, teacher = (np.stack(v) for v in zip(*(get(r) for r in rows), strict=True))
        axes = Rotation.from_quat([r["reference_rotation_xyzw"] for r in rows]).as_matrix()
        proposed = same_noise_pair(model, rgb, s, int(rng.integers(2**31)))
        term, (progress, wrist, jaw) = physical_loss(arm, s, proposed, teacher, axes)
        updates += 1
        if updates == 1 or updates % 8 == 0:
            print(json.dumps(dict(sampled_pinch_step=calls, progress=float(progress.detach()),
                                  rotation=float(wrist.detach()), aperture=float(jaw.detach()))), flush=True)
        return base + .66*term, current

    def signed(path, doc):
        if path.name == "protocol.json":
            doc |= dict(same_tree_sampled_pinch=SCHEMA, inputs=doc["inputs"] | pins,
                        enrolled_approach_trees=sorted(opened), physical_reference_is_label_only=True)
        if path.name == "fit.json":
            require_hashes(pins)
            if not updates:
                raise ValueError("No actual free-sampled grasp training occurred")
            doc["results"][stock.TCP_AND_JOINTS] |= dict(same_tree_sampled_pinch=SCHEMA,
                                                        sampled_pinch_updates=updates)
        return save(path, doc)

    with patch.object(stock, "wrist_flow", augmented), patch.object(stock, "save", signed):
        reserve.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "labels", "fit", "branch", "shift-evidence", "urdf", "wrist", "axis",
                "joint4", "local-pinch", "continuation", "output"):
        p.add_argument("--"+key, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--visited", type=lambda s: Path(s).resolve(), required=True, action="append")
    p.add_argument("--steps", type=int, default=288)
    p.add_argument("--lr", type=float, default=8.e-6)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    if a.steps < 6 or a.lr <= 0:
        p.error("Use consecutive action sampling across all correction types")
    torch.set_num_threads(2)
    run(a)
