"""Timing and Cartesian action contract for the research-only Lite6 policy."""

import numpy as np
from scipy.spatial.transform import Rotation


SCHEMA = "lite6_tcp_delta7_10hz_v1"
ACTION_DIM = 7
PERIOD_NS = 100_000_000
HORIZON = 16
EXECUTE_STEPS = 4
MAX_OBSERVATION_AGE_NS = 300_000_000
MAX_CAMERA_AGE_NS = 80_000_000
MAX_STEREO_SKEW_NS = 55_000_000
MAX_JOINT_AGE_NS = 55_000_000
MAX_CMD_AGE_NS = 55_000_000
MAX_GAP_M = 2 * .0089
MAX_STEP_M = .035
MAX_STEP_RAD = .22


def check_horizon(steps):
    if not 10 <= steps <= 50:
        raise ValueError("Action chunk length must be 10 to 50 ticks")


def pose_array(value):
    """Use quaternion poses on disk and at the robot interface."""
    pose = np.asarray(value, dtype=np.float64)
    if (pose.ndim not in (1, 2) or pose.shape[-1] != 8 or not np.isfinite(pose).all()
            or np.any(np.abs(np.linalg.norm(pose[..., 3:7], axis=-1) - 1.) > 1.e-4)
            or np.any((pose[..., 7] < -1.e-5) | (pose[..., 7] > MAX_GAP_M + 1.e-5))):
        raise ValueError("Expected xyz (m), unit xyzw quaternion and physical jaw gap (m)")
    return pose


def observation_state(measured_pose):
    pose = pose_array(measured_pose)
    return np.concatenate([pose[..., :3], Rotation.from_quat(pose[..., 3:7]).as_rotvec() / np.pi,
                           (pose[..., 7:] / MAX_GAP_M) * 2. - 1.], axis=-1).astype(np.float32)


def relative_actions(anchor, targets):
    """First setpoint relative to the measured TCP; later steps to the previous setpoint."""
    anchor, goals = pose_array(anchor), pose_array(targets)
    if anchor.shape != (8,) or goals.ndim != 2 or not len(goals):
        raise ValueError("Expected a measured anchor and a nonempty pose sequence")
    prior = np.concatenate([anchor[None], goals[:-1]])
    rotation = Rotation.from_quat(goals[:, 3:7]) * Rotation.from_quat(prior[:, 3:7]).inv()
    return np.column_stack([goals[:, :3] - prior[:, :3], rotation.as_rotvec(), goals[:, 7]])


def safe_actions(actions):
    a = np.asarray(actions, dtype=np.float64)
    if a.ndim < 1 or a.shape[-1] != ACTION_DIM or not np.isfinite(a).all():
        raise ValueError("Expected finite seven-dimensional Cartesian actions")
    if (np.any(np.linalg.norm(a[..., :3], axis=-1) > MAX_STEP_M + 1.e-7)
            or np.any(np.linalg.norm(a[..., 3:6], axis=-1) > MAX_STEP_RAD + 1.e-7)
            or np.any((a[..., 6] < -1.e-5) | (a[..., 6] > MAX_GAP_M + 1.e-5))):
        raise ValueError("Action exceeds the research controller's TCP or gripper bounds")
    return a


def normalize_actions(actions):
    a = safe_actions(actions).copy()
    a[..., :3] /= MAX_STEP_M
    a[..., 3:6] /= MAX_STEP_RAD
    a[..., 6] = 2. * (a[..., 6] / MAX_GAP_M) - 1.
    return a.astype(np.float32)


def denormalize_actions(actions):
    a = np.array(actions, dtype=np.float64, copy=True)
    if a.ndim < 1 or a.shape[-1] != ACTION_DIM or not np.isfinite(a).all():
        raise ValueError("Expected finite seven-dimensional normalized actions")
    a[..., :3] *= MAX_STEP_M
    a[..., 3:6] *= MAX_STEP_RAD
    a[..., 6] = (a[..., 6] + 1.) * .5 * MAX_GAP_M
    return a


def integrate(anchor, actions):
    anchor, actions = pose_array(anchor), safe_actions(actions)
    if anchor.shape != (8,) or actions.ndim != 2 or not len(actions):
        raise ValueError("Expected one anchor and an ordered action prefix")
    p, rot, result = anchor[:3].copy(), Rotation.from_quat(anchor[3:7]), []
    for row in actions:
        p += row[:3]
        rot = Rotation.from_rotvec(row[3:6]) * rot
        result.append([*p, *rot.as_quat(), np.clip(row[6], 0., MAX_GAP_M)])
    return np.asarray(result)


def prefix_targets(anchor, chunk, observation_ns, now_ns, count=EXECUTE_STEPS):
    chunk = np.asarray(chunk)
    if chunk.ndim != 2 or chunk.shape[1] != ACTION_DIM or not np.isfinite(chunk).all():
        raise ValueError("Invalid action sequence")
    check_horizon(len(chunk))
    if not (0 < count < len(chunk) and 0 <= now_ns - observation_ns <= MAX_OBSERVATION_AGE_NS):
        raise ValueError("Stale observation or invalid receding-horizon execution length")
    return integrate(anchor, chunk[:count])


def causal_sample(history, stamp_ns, max_age_ns):
    """Return the freshest eligible stamped value, tolerating callback reordering."""
    return max((row for row in history if 0 <= stamp_ns - row[0] <= max_age_ns),
               key=lambda row: row[0], default=None)


def camera_pair(stamp_ns, wrist, overview):
    pair = [causal_sample(wrist, stamp_ns, MAX_CAMERA_AGE_NS),
            causal_sample(overview, stamp_ns, MAX_CAMERA_AGE_NS)]
    if any(row is None for row in pair) or abs(pair[0][0] - pair[1][0]) > MAX_STEREO_SKEW_NS:
        return None
    return pair
