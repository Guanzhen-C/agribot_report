"""Observation size and discrete actions shared by training and Gazebo."""

import numpy as np

IMAGE_SIZE = (128, 96)
MAX_ACTIONS = 13
STAGE_ACTIONS = {0: -1, 1: 1}
COMMIT = 2


def depth_observation(depth):
    """Find the narrow, near-field stem above the fruit in the pregrasp image."""
    if depth.shape != (480, 640):
        raise ValueError(f"The wrist camera must deliver 640x480 depth, got {depth.shape}")
    roi = depth[80:165, 229:411]
    rows, cols = np.nonzero((roi > .075) & (roi < .18))
    coverage = len(np.unique(rows)) / roi.shape[0]
    if len(cols) < 200 or coverage < .5 or np.ptp(np.quantile(cols, [.1, .9])) > 28:
        raise ValueError("No isolated, near-field stem in the wrist camera")
    return np.array([(np.median(cols) + 229 - 320) / 48,
                     np.median(roi[rows, cols]) / .18, coverage], dtype=np.float32)


def depth_rule(observation):
    lateral = observation[0]
    return COMMIT if abs(lateral) <= .075 else (0 if lateral > 0 else 1)
