"""Causal measured proof for the existing loaded short-retreat branch."""

import math

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_anchor_stability_trial as still
from .orchard_branch_matched_fit import SHORT, SOURCE_WINDOW, normalized
from .stem_match_plan import BASE_MATCH_M, BASE_MATCH_RAD, TCP_MATCH_M, TCP_MATCH_RAD, pose_gap


JOINT_SLOP_RAD = .012
MOTION_GOAL_MATCH_M = 1e-6
CONTACT_WINDOW_NS = 350_000_000
CONTACT_GAP_NS = 150_000_000
HIL_TARGET = "::fruit::grasp_stem"


def signed_delta(start, stem):
    s = np.asarray(stem, dtype=float)
    if s.shape != (3,) or not np.isfinite(s).all() or abs(np.linalg.norm(s)-1.) > 1e-6:
        raise ValueError("The existing checked approach needs a measured unit stem axis")
    tool = Rotation.from_quat(start[3:]).apply([0., 0., 1.])
    projected = tool-np.dot(tool, s)*s
    side = np.linalg.norm(projected)
    if side < 1e-6:
        raise ValueError("The checked short branch has no signed lateral direction")
    return -SHORT[0]*projected/side-SHORT[1]*s


def settled_before(wrist, body_ns, floor_ns, checked_at, base, goal, packets):
    if wrist <= 0 or body_ns <= floor_ns or not 0 <= wrist-body_ns <= still.WRIST_GAP_NS:
        return []
    window = still.Window(base, goal)
    for row in packets:
        if row["ns"] <= body_ns:
            window.offer(row)
    proof = window.proof(floor_ns, checked_at)
    if not proof or proof[-1]["ns"] != body_ns:
        return []
    return proof


def contact_pair(model, samples, floor, now):
    tags = []
    for side in (1, 2):
        selected = []
        for stamp, names in samples[str(side)]:
            if (floor < stamp <= now and now-stamp <= CONTACT_WINDOW_NS and
                    any(f"::{model}{HIL_TARGET}" in "::"+n for n in names) and
                    any(f"::manipulator_finger{side}::" in n for n in names)):
                selected.append(stamp)
        tags.append(selected)
    return bool(any(abs(a-b) <= CONTACT_GAP_NS for a in tags[0] for b in tags[1]))


def assess(motion, query):
    """Reject partial, rotated, stale or no-longer-held motion before any feature change."""
    if not motion:
        return dict(accepted=False, reason="missing_executed_retreat")
    if (query["held"] != motion["model"] or query["requested"] != motion["model"] or query["deposited"] or
            not query["parked"] or not query["unrestrained"] or tuple(motion["branch"]) != SHORT):
        return dict(accepted=False, reason="identity_or_mode")
    if not 0 < motion["dispatch_ns"] < motion["finished_ns"] < query["wrist_ns"] <= query["decision_ns"]:
        return dict(accepted=False, reason="causal_clock")
    if not motion["finished_wall_ns"] < query["joint_wall_ns"] <= query["wall_ns"]:
        return dict(accepted=False, reason="stale_joints")
    proof = settled_before(query["wrist_ns"], query["body_ns"], motion["finished_ns"], query["wall_ns"],
                           motion["base_start"], motion["goal"], query["body_packets"])
    if not proof or query["base"] != proof[-1]["pose"]:
        return dict(accepted=False, reason="missing_continuous_base")
    drift, turn = pose_gap(motion["base_start"], query["base"])
    if drift > BASE_MATCH_M or turn > BASE_MATCH_RAD:
        return dict(accepted=False, reason="moved_base")
    if not contact_pair(motion["model"], query["contact"], motion["finished_ns"], query["decision_ns"]):
        return dict(accepted=False, reason="no_fresh_same_fruit_contact")
    start, goal, reached = (np.asarray(x, dtype=float) for x in (motion["start"], motion["goal"], query["tcp"]))
    if any(x.shape != (7,) or not np.isfinite(x).all() or np.linalg.norm(x[3:]) < 1e-8 for x in (start, goal, reached)):
        return dict(accepted=False, reason="invalid_pose")
    delta = signed_delta(start, motion["stem"])
    goal_gap, goal_turn = pose_gap([*(start[:3]+delta), *start[3:]], goal)
    if goal_gap > MOTION_GOAL_MATCH_M or goal_turn > MOTION_GOAL_MATCH_M:
        return dict(accepted=False, reason="different_planned_goal")
    error, orientation = pose_gap(reached, goal)
    distance = np.linalg.norm(delta)
    projection = float(np.dot(reached[:3]-start[:3], delta)/distance)
    lateral = float(np.linalg.norm(reached[:3]-start[:3]-delta*(projection/distance)))
    if (error > TCP_MATCH_M or orientation > TCP_MATCH_RAD or lateral > TCP_MATCH_M or
            not SOURCE_WINDOW[0] <= projection/distance <= SOURCE_WINDOW[1]):
        return dict(accepted=False, reason="signed_endpoint",
                    projected_m=projection, cross_track_m=lateral, terminal_error_m=error, terminal_error_rad=orientation)
    diffs = [abs(query["joints"].get(k, math.inf)-v) for k, v in motion["joint_goal"].items()]
    if not diffs or not all(math.isfinite(x) and x < JOINT_SLOP_RAD for x in diffs):
        return dict(accepted=False, reason="joint_endpoint")
    return dict(accepted=True, reason="measured_loaded_endpoint", projected_m=projection,
                displacement_m=float(np.linalg.norm(reached[:3]-start[:3])), cross_track_m=lateral,
                terminal_error_m=error, terminal_error_rad=orientation, base_drift_m=drift,
                base_drift_rad=turn, body_samples=len(proof), peak_joint_error_rad=max(diffs))


def qualify(state, evidence):
    if not evidence["accepted"]:
        return state, evidence["reason"]
    return normalized(state, SHORT, evidence["projected_m"])
