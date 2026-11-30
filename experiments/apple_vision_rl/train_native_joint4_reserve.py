"""Teach fourth-axis reserve from independent physical orchard recovery examples."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import train_native_wrist_horizon as wrist
from .continuous_chunk import HORIZON
from .export_physical_axis_recovery import SCHEMA
from .fit_continuous_launch_balance import PROMPT
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read


CHANNELS = (0, 1, 2, 5, 4, 3, 6)


def axis_loss(state, proposal, original, arm):
    # The generic reserve term reads the sixth channel. Reindex only its training input.
    q4 = torch.as_tensor(state[:, 11], device=proposal.device, dtype=torch.float32)
    return wrist.reserve_loss(q4, proposal[..., CHANNELS], original[..., CHANNELS],
                              arm.low[3], arm.high[3], float(arm.rate[3]))


def examples(a):
    doc = read(a.joint4)
    manifest = a.data/"manifest.json"
    pins = doc["inputs"] | fingerprints([manifest, a.urdf, a.joint4, Path(__file__)])
    if doc["schema"] != SCHEMA or doc["joint"] != 4 or any(
            doc["inputs"].get(str(p)) != pins[str(p)] for p in (manifest, a.urdf)):
        raise ValueError("Bind real fourth-axis recovery windows to this precise plant and training split")
    require_hashes(pins)
    bank = read(manifest)["rows"]
    held = {r["tree"] for r in bank if r["split"] != "train"}
    train = {(r["tree"], r["site"]) for r in bank if r["split"] == "train"}
    groups = defaultdict(list)
    for index, row in enumerate(doc["rows"]):
        if (row["tree"] in held or (row["tree"], row["site"]) not in train or row["joint"] != 4 or
                row["fourth_target_margin_rad"]-row["start_rad"] < .0079):
            raise ValueError("Require actual inward fourth-axis commands from training trees")
        groups[row["tree"]].append(index)
    arrays = Path(doc["arrays"])
    if len(groups) < 2 or len(doc["rows"]) < 6 or str(arrays) not in pins:
        raise ValueError("Cannot train fourth-axis reserve from a single demonstration")
    with np.load(arrays, allow_pickle=False) as f:
        x, s, y = (f[k] for k in ("images", "state", "actions"))
    n = len(doc["rows"])
    if (x.shape != (n,2,3,256,256) or s.shape != (n,14) or y.shape != (n,HORIZON,7) or x.dtype != np.uint8):
        raise ValueError("Original synchronized camera and actuator ABI are unchanged")
    return x, s, y, groups, pins


def run(a):
    x, s, y, groups, pins = examples(a)
    stock = wrist.base.full
    base, save = stock.wrist_flow, stock.save
    trees = sorted(groups)
    rng = np.random.default_rng(63104)
    step, updates = 0, 0

    def learn(model, arm, views, feedback, text, targets):
        nonlocal step, updates
        normal, current = base(model, arm, views, feedback, text, targets)
        step += 1
        if step % 8 != 3:
            return normal, current
        chosen = [rng.choice(groups[t]) for t in rng.choice(trees, 2, replace=False)]

        def supervise(_axis6, pred, ref, _lo, _hi):
            return axis_loss(s[chosen], pred, ref, arm)

        with patch.object(stock, "directed_wrist_loss", supervise):
            auxiliary, fourth = base(model, arm, x[chosen], s[chosen], [PROMPT]*2, y[chosen])
        updates += 1
        if updates == 1 or updates % 8 == 0:
            print(json.dumps(dict(joint4_at_step=step, observed_axis_reserve_loss=float(fourth.detach()))), flush=True)
        return normal + .45*auxiliary, current

    def sealed(path, doc):
        if path.name == "protocol.json":
            doc |= dict(inputs=doc["inputs"] | pins, physical_fourth_axis_trees=trees,
                        unchanged_vla_policy_contract=True)
        if path.name == "fit.json":
            require_hashes(pins)
            doc["results"][stock.TCP_AND_JOINTS] |= dict(physical_fourth_axis_updates=updates)
        return save(path, doc)

    with patch.object(stock, "wrist_flow", learn), patch.object(stock, "save", sealed):
        wrist.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "labels", "fit", "branch", "shift-evidence", "urdf", "wrist", "axis",
              "local-pinch", "continuation", "joint4", "output"):
        p.add_argument("--"+k, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--visited", action="append", type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--lr", type=float, default=4.8e-6)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    a = p.parse_args()
    if a.steps < 1 or a.lr <= 0:
        p.error("Use a positive training schedule")
    torch.set_num_threads(2)
    run(a)
