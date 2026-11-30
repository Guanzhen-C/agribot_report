"""Bounded forward observations, not grasp or drive authorizations."""

import math

import numpy as np

from .fruit_target import ordered_pair
from .repark import reacquire
from .visual_tracks import actual_coordinates


SCHEMA = "mounted-active-observation-v1"
OFFSETS = (0., .20, .36, .52, .68)
REFERENCE_OFFSET = .36
MIN_MOVE, MAX_MOVE = .18, .60
HORIZON = 2
DISCOUNT = .95
MIN_MARGIN, OBSERVATION_REACH = 24, .76
MOVE_COST, METRE_COST = .06, .12


def legal_successors(current, valid):
    return [i for i, good in enumerate(valid) if good and MIN_MOVE <= OFFSETS[i]-OFFSETS[current] <= MAX_MOVE]


def certify(candidates, base, locked=None):
    """Keep a unique earlier singleton; abstain rather than bind it to another apple."""
    evidence = [item for item in candidates if item["coarse_reach"]]
    if locked is not None and reacquire(locked, candidates, base) is None:
        return None, locked
    try:
        return ordered_pair(candidates), locked
    except ValueError:
        if locked is None and len(evidence) == 1:
            locked, = actual_coordinates(evidence, base)
        return None, locked


def observation_features(depth, probability, candidates):
    """Small spatial summaries from the same sensor interface as the mobile run."""
    if depth.shape != (240, 320) or probability.shape != (120, 160) or not np.isfinite(probability).all():
        raise ValueError("Active view policy expects registered 320x240 RGB-D inference")
    valid = np.isfinite(depth) & (depth >= .04) & (depth <= 2.)
    blocked = valid & (depth < .42)
    metric = np.where(valid, np.minimum(depth, 2.)*.5, 1.)

    def pool(array):
        h, w = array.shape
        return array.reshape(6, h//6, 8, w//8).mean(axis=(1, 3)).ravel()

    eligible = sorted((item for item in candidates if item["coarse_reach"]), key=lambda r: -r["confidence"])
    features = [min(len(eligible), 6)/6.]
    for index in range(3):
        if index >= len(eligible):
            features.extend([0.]*5)
            continue
        item = eligible[index]
        u, v = item["uv"]
        features.extend((u/320, v/240, item["distance_to_shoulder_m"], item["confidence"],
                         min(item["corroborating_pixels"], 500)/500))
    result = np.asarray([*features, *pool(metric), *pool(blocked), *pool(probability)], dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Invalid feature values")
    return result


FEATURE_DIM = 160


def transition_features(visual, current, successor, remaining, tracked, *, include_camera=True):
    if (visual.shape != (FEATURE_DIM,) or not np.isfinite(visual).all() or
            successor not in legal_successors(current, np.ones(len(OFFSETS), dtype=bool)) or not 1 <= remaining <= HORIZON):
        raise ValueError("Invalid view policy transition")
    return np.r_[visual if include_camera else np.zeros_like(visual), OFFSETS[current],
                 OFFSETS[successor]-OFFSETS[current], OFFSETS[successor], remaining/HORIZON, float(tracked)].astype(np.float32)


def move_cost(current, successor):
    return MOVE_COST+METRE_COST*(OFFSETS[successor]-OFFSETS[current])


def wrong_or_right(pair, expected_world, base):
    if pair is None:
        return 0
    from .fruit_target import AMBIGUITY_M, BIND_RADIUS_M

    measured = actual_coordinates(pair, base)
    costs = [(math.dist(point, expected_world[index]), math.dist(point, expected_world[1-index]))
             for index, point in enumerate(measured)]
    return 1 if all(own <= BIND_RADIUS_M and other-own >= AMBIGUITY_M for own, other in costs) else -1
