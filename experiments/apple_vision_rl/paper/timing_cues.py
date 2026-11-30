"""Approach-frame sensing for a local VLA decision, without guard or contact inputs."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from task_vla_wire import ALLOWED, Action, VIEW_SHAPE
from .catalog import file_hash
from .joint_stations import read


SCHEMA = "orchard-approach-progress-v1"
PROGRESS_LENGTH = .075
CHOICES = (Action.ADVANCE, Action.CLOSE, None)
MODES = ("snapshot", "base_history", "approach_history", "progress_supervised")
MIN_MARGIN = .12
MAX_BONUS = 1.10


@dataclass(frozen=True)
class SensorFrame:
    xyz: np.ndarray
    axis: np.ndarray
    opening: np.ndarray
    visual: np.ndarray


def measure(views, state, *, cover=False):
    views, raw = np.asarray(views), np.asarray(state)
    if views.shape != VIEW_SHAPE or len(raw) < 20 or not np.isfinite(raw[:8]).all():
        raise ValueError("Invalid timing sensor frame")
    axis = raw[5:8].astype(float)
    norm = np.linalg.norm(axis)
    if not .97 <= norm <= 1.03:
        raise ValueError("The tool axis is not a measured unit vector")
    wrist = views[0, :, 32:224, 32:224].astype(np.float32)/255.
    ranges = views[1, 0, 32:224, 32:224].astype(np.float32)/255.
    if cover:
        wrist[:, 32:192, 32:160] = 0.
        ranges[32:192, 32:160] = 0.
    dep = ranges.reshape(3, 64, 3, 64).transpose(0, 2, 1, 3)
    valid = dep > 0.
    visual = np.r_[wrist.mean(axis=(1, 2)), wrist.std(axis=(1, 2)), valid.mean(axis=(2, 3)).ravel(),
                   (dep.sum(axis=(2, 3))/np.maximum(valid.sum(axis=(2, 3)), 1.)).ravel()]
    return SensorFrame(raw[2:5].astype(float)*.5, axis/norm, raw[:2].astype(float), visual)


def displacement(now, reference):
    diff = now.xyz-reference.xyz
    along = float(diff@reference.axis)
    across = float(np.linalg.norm(diff-along*reference.axis))
    return along, across, float(now.axis@reference.axis)


def features(now, prior, anchor, mode):
    if mode not in MODES:
        raise ValueError("Unknown timing feature mode")
    if mode == "snapshot":
        base = np.r_[now.xyz, now.axis]
        motion = np.zeros(10)
        history = np.zeros_like(now.visual)
    elif mode == "base_history":
        base = np.r_[now.xyz, now.axis]
        motion = np.r_[(now.xyz-anchor.xyz)/PROGRESS_LENGTH, (now.xyz-prior.xyz)/PROGRESS_LENGTH,
                       now.opening-anchor.opening, now.opening-prior.opening]
        history = now.visual-anchor.visual
    else:
        base = np.zeros(6)
        along, across, alignment = displacement(now, anchor)
        da, db, angle = displacement(now, prior)
        motion = np.r_[along/PROGRESS_LENGTH, across/PROGRESS_LENGTH, alignment-1.,
                       da/PROGRESS_LENGTH, db/PROGRESS_LENGTH, angle-1.,
                       now.opening-anchor.opening, now.opening-prior.opening]
        history = now.visual-anchor.visual
    return np.r_[base, now.opening, now.visual, motion, history].astype(np.float32)


def distance_rule(now, anchor):
    along, across, alignment = displacement(now, anchor)
    if min(now.opening) < .78 or across > .014 or alignment < .985:
        return None
    if -.008 <= along <= .012:
        return Action.ADVANCE
    if .063 <= along <= .091:
        return Action.CLOSE
    return None


def verdict(scores):
    values = np.asarray(scores, dtype=float)
    if values.shape != (len(Action),) or not np.isfinite(values).all():
        raise ValueError("Timing fusion needs the original finite VLA scores")
    order = np.argsort(values, kind="stable")
    return Action(int(order[-1])), float(values[order[-1]]-values[order[-2]])


def rerank(phase, scores, proposal, confirmation):
    raw, margin = verdict(scores)
    if ((raw in ALLOWED.get(phase, ()) and margin >= MIN_MARGIN) or proposal not in CHOICES[:2] or
            proposal not in ALLOWED.get(phase, ()) or proposal != confirmation):
        return None
    shifted = np.asarray(scores, dtype=float).copy()
    shifted[int(proposal)] += MAX_BONUS
    action, new_margin = verdict(shifted)
    if action != proposal or new_margin < MIN_MARGIN:
        return None
    return dict(action=action, margin=new_margin, original_action=raw, original_margin=margin, scores=shifted.tolist())


class TimingVotes:
    def __init__(self, head):
        head = Path(head).resolve()
        self.plan = read(head)
        self.source = str(head)
        if self.plan["schema"] != SCHEMA:
            raise ValueError("Unexpected timing-head artifact schema")
        self.models = []
        for row in self.plan["models"]["progress_supervised"]:
            path = Path(row["path"])
            if file_hash(path) != row["sha256"] or not .85 <= row["threshold"]:
                raise ValueError("Use the archived calibrated timing models")
            with np.load(path, allow_pickle=False) as data:
                self.models.append((row["threshold"], {k: data[k] for k in data.files}))
        if len(self.models) != 3:
            raise ValueError("Timing integration requires three fixed models")

    @staticmethod
    def infer(row, x):
        x = (x-row["mean"])/row["sd"]
        for layer in (0, 2, 4):
            x = row[f"{layer}.weight"]@x+row[f"{layer}.bias"]
            if layer < 4:
                x = x/(1.+np.exp(-np.clip(x, -40., 40.)))
        scores = np.exp(x[:3]-x[:3].max())
        p = scores/scores.sum()
        remaining = 1.25/(1.+np.exp(-np.clip(x[3], -40., 40.)))
        return p, float(remaining)

    def __call__(self, now, prior, anchor):
        feature = features(now, prior, anchor, "progress_supervised")
        votes = []
        records = []
        for threshold, data in self.models:
            probs, remaining = self.infer(data, feature)
            best = int(probs.argmax())
            runner = float(probs[best])
            action = CHOICES[best] if runner >= threshold else None
            if ((action == Action.ADVANCE and remaining < .42) or
                    (action == Action.CLOSE and remaining > .25)):
                action = None
            votes.append(action)
            records.append(dict(probabilities=probs.tolist(), remaining_fraction=remaining,
                                call=None if action is None else action.name))
        choice = votes[0] if all(v == votes[0] for v in votes) else None
        return choice, records
