"""Train the normal VLA flow to preserve its wrist reserve across adjacent prefixes."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import train_native_close_continuation as base
from .continuous_chunk import EXECUTE_STEPS
from .native_joint_chunk import NativeChunk
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read


SCHEMA = "witnessed-native-wrist-reserve-horizon-v1"
PREFIXES = 3


def wrist_path(start, actions, lower, upper, rate):
    """Unroll the installed native per-axis rate and joint limit encoding."""
    q = start.float().clamp(lower, upper)
    reserve = []
    for z in actions[:, :PREFIXES*EXECUTE_STEPS, 5].float().clamp(-1., 1.).unbind(1):
        space = torch.where(z >= 0., upper-q, q-lower).clamp(min=0., max=rate)
        q = q + z*space
        reserve.append(torch.minimum(q-lower, upper-q))
    return torch.stack(reserve, dim=1)


def reserve_loss(start, proposed, witnessed, lower, upper, rate):
    wanted = wrist_path(start, witnessed, lower, upper, rate).reshape(-1, PREFIXES, EXECUTE_STEPS)
    predicted = wrist_path(start, proposed, lower, upper, rate).reshape_as(wanted)
    initial = torch.minimum(start-lower, upper-start).float()
    # Never request an amount of reserve the real expert did not demonstrate.
    protected = torch.minimum(wanted.amin(dim=-1), initial[:, None].clamp(max=.120))
    requested = torch.minimum(wanted[..., -1], initial[:, None] + wanted.new_tensor([.035, .065, .090]))
    dipping = F.relu(protected-predicted.amin(dim=-1)-.0015)/.025
    endpoint = F.relu(requested-predicted[..., -1]-.003)/.045
    near = ((.45-initial)/.27).clamp(0., 1.)
    weights = wanted.new_tensor([.52, .30, .18])
    errors = .65*F.smooth_l1_loss(dipping, torch.zeros_like(dipping), beta=.5, reduction="none")
    errors += .35*F.smooth_l1_loss(endpoint, torch.zeros_like(endpoint), beta=.5, reduction="none")
    return ((errors*weights).sum(dim=1)*near).mean()


def run(a):
    doc = read(a.wrist)
    new = doc.get("additional_physical_trees", {})
    if len(new) < 2 or sum(new.values()) < 6:
        raise ValueError("Require multiple physically observed near-limit corrections")
    plant = NativeChunk(a.urdf)
    rate = float(plant.rate_step[5])
    stock = base.full
    baseline, writer = stock.directed_wrist_loss, stock.save
    pins = fingerprints([a.wrist, a.urdf, Path(__file__)])
    updates = 0

    def learn(start, predicted, teacher, lower, upper):
        nonlocal updates
        previous = baseline(start, predicted, teacher, lower, upper)
        objective = reserve_loss(start, predicted, teacher, lower, upper, rate)
        updates += 1
        if updates == 1 or updates % 20 == 0:
            print(json.dumps(dict(wrist_horizon_step=updates, reserve_loss=float(objective.detach()))), flush=True)
        return previous + .28*objective

    def certified(path, record):
        if path.name == "protocol.json":
            record |= dict(inputs=record["inputs"] | pins, native_wrist_horizon=SCHEMA,
                           window_prefixes=PREFIXES, no_runtime_joint_edit=True)
        if path.name == "fit.json":
            require_hashes(pins)
            record["results"][stock.TCP_AND_JOINTS] |= dict(native_wrist_horizon=SCHEMA,
                                                           wrist_horizon_updates=updates)
        return writer(path, record)

    with patch.object(stock, "directed_wrist_loss", learn), patch.object(stock, "save", certified):
        base.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "labels", "fit", "branch", "shift-evidence", "urdf", "wrist", "axis",
              "local-pinch", "continuation", "output"):
        p.add_argument("--"+k, type=lambda v: Path(v).resolve(), required=True)
    p.add_argument("--visited", type=lambda v: Path(v).resolve(), action="append", required=True)
    p.add_argument("--steps", type=int, default=256)
    p.add_argument("--lr", type=float, default=5.e-6)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    if args.steps <= 0 or args.lr <= 0.:
        p.error("Use a positive adaptation schedule")
    torch.set_num_threads(2)
    run(args)
