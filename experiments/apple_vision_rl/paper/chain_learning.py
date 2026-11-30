"""Validated inputs and portable inference for the harvest-stage scoring model."""

from collections import defaultdict

import numpy as np

from .chain_features import FEATURE_SIZE, GEOMETRY_SIZE, SCHEMA
from .chain_sweep import (APPROACH_SIZE, APPROACH_WIDTH, RETREATS, RETREAT_SIZE, RETREAT_WIDTH,
                          SCHEMA as SWEEP_SCHEMA, SWEEP_SIZE)


STAGES = ("approach", "payload_escape", "tray_transfer", "stow_after_release")
METHODS = ("approach", "flat", "chain", "paired", "budget")
REPEAT_SCHEMA = "fixed-scene-chain-repeats-v1"
BODY_SCHEMA = "paired-static-onboard-rgbd-v1"


def validate_labels(labels):
    if len(labels) != len(STAGES):
        raise ValueError("Wrong chain label length")
    alive = True
    output = []
    for value in labels:
        if alive:
            if type(value) is not int or value not in (0, 1):
                raise ValueError("Missing or invalid outcome for an attempted stage")
            output.append(value)
            alive = value == 1
        elif value is None:
            output.append(-1)
        else:
            raise ValueError("Stages after the first failed stage must be unobserved")
    return output


def counterfactual_pairs(stations, sites, labels, *, seed, max_per_site=64):
    """Prefer complete options to approach-positive, payload-escape-negative options of the same fruit."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, site in enumerate(sites):
        groups[site].append(i)
    pairs = []
    for group in groups.values():
        complete = [i for i in group if np.all(labels[i] == 1)]
        stopped = [i for i in group if labels[i, 0] == 1 and labels[i, 1] == 0]
        candidates = [(i, j) for i in complete for j in stopped if stations[i] != stations[j]]
        if len(candidates) > max_per_site:
            candidates = [candidates[i] for i in rng.choice(len(candidates), max_per_site, replace=False)]
        pairs.extend(candidates)
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def matched_stage_pairs(stations, sites, angles, labels, *, seed, max_per_site=64):
    """Change parking, but hold fruit and attempted angle fixed across a later-stage change."""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, (site, angle) in enumerate(zip(sites, angles, strict=True)):
        groups[site, tuple(angle)].append(i)
    by_fruit = defaultdict(list)
    for (site, _), group in groups.items():
        complete = [i for i in group if np.all(labels[i] == 1)]
        later_failure = [i for i in group if labels[i, 0] == 1 and np.any(labels[i, 1:] == 0)]
        by_fruit[site].extend((i, j) for i in complete for j in later_failure if stations[i] != stations[j])
    pairs = []
    for candidates in by_fruit.values():
        if len(candidates) > max_per_site:
            candidates = [candidates[i] for i in rng.choice(len(candidates), max_per_site, replace=False)]
        pairs.extend(candidates)
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


class Scorer:
    """Run the model as NumPy layers inside the ROS ABI, without a training dependency."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.method = str(data["method"].item())
            self.schema = str(data["schema"].item())
            if self.schema not in (SCHEMA, SWEEP_SCHEMA) or self.method not in METHODS:
                raise ValueError("Unknown chain checkpoint schema or method")
            self.sweep = self.schema == SWEEP_SCHEMA
            self.feature_size = SWEEP_SIZE if self.sweep else FEATURE_SIZE
            self.angles = data["angles"].tolist() if "angles" in data else None
            if self.angles is not None:
                angles = np.asarray(self.angles)
                if (angles.ndim != 2 or angles.shape[1] != 2 or not 1 <= len(angles) <= 32 or
                        not np.isfinite(angles).all() or np.any(np.abs(angles[:, 0]) > np.pi) or
                        np.any(np.abs(angles[:, 1]) > .8) or len(np.unique(angles, axis=0)) != len(angles)):
                    raise ValueError("Invalid candidate directions in the checkpoint")
            shapes = dict(voxels1=(64, GEOMETRY_SIZE), voxels2=(32, 64),
                          kinematics=(16, FEATURE_SIZE-GEOMETRY_SIZE), fusion=(32, 48), output=(len(STAGES), 32))
            if self.sweep:
                shapes.update(approach_profile=(APPROACH_WIDTH, APPROACH_SIZE), approach_residual=(1, 32+APPROACH_WIDTH),
                              retreat_profile=(RETREAT_WIDTH, RETREAT_SIZE), loaded_residual=(2, 32+RETREAT_WIDTH))
            self.layers = {}
            for name, shape in shapes.items():
                w, b = data[f"{name}.weight"], data[f"{name}.bias"]
                if w.shape != shape or b.shape != shape[:1] or not np.isfinite(w).all() or not np.isfinite(b).all():
                    raise ValueError(f"Invalid layer weights for {name}")
                self.layers[name] = (w, b)

    def logits(self, features):
        inputs = np.asarray(features, dtype=np.float32)
        if inputs.ndim != 2 or inputs.shape[1] != self.feature_size or not np.isfinite(inputs).all():
            raise ValueError("Invalid candidate tensor")

        def layer(x, name, activate=True):
            weight, bias = self.layers[name]
            y = x@weight.T+bias
            return np.maximum(y, 0) if activate else y

        grid = layer(layer(inputs[:, :GEOMETRY_SIZE], "voxels1"), "voxels2")
        joints = layer(inputs[:, GEOMETRY_SIZE:FEATURE_SIZE], "kinematics")
        fused = layer(np.concatenate([grid, joints], axis=1), "fusion")
        logits = layer(fused, "output", activate=False)
        if self.sweep:
            paths = FEATURE_SIZE+APPROACH_SIZE
            incoming = layer(inputs[:, FEATURE_SIZE:paths], "approach_profile")
            outgoing = layer(inputs[:, paths:].reshape(len(inputs), len(RETREATS), RETREAT_SIZE), "retreat_profile").max(axis=1)
            logits[:, :1] += layer(np.concatenate([fused, incoming], axis=1), "approach_residual", activate=False)
            logits[:, 1:3] += layer(np.concatenate([fused, outgoing], axis=1), "loaded_residual", activate=False)
        return logits

    def score(self, features):
        logits = self.logits(features)
        log_probs = -np.logaddexp(0, -logits)
        if self.method in ("approach", "flat"):
            return np.exp(log_probs[:, 0])
        return np.exp(log_probs.sum(axis=1))
