"""Bounded, same-pose reobservation after a premature VLA closure proposal."""

import math

from task_vla_wire import ALLOWED, Action


MAX_OBSERVATIONS = 3
MIN_SPACING_NS = 60_000_000
MAX_RAW_GAP = 1.0
TCP_DRIFT_M = .004


class PregraspRetry:
    def __init__(self, min_margin):
        if not math.isfinite(min_margin) or min_margin <= 0.:
            raise ValueError("Invalid VLA decision margin")
        self.min_margin = min_margin
        self.records = []

    def observe(self, stamps, tcp, raw_action, scores):
        if len(self.records) >= MAX_OBSERVATIONS:
            raise RuntimeError("Pregrasp reobservation budget exhausted")
        if len(scores) != len(Action) or len(stamps) != 2 or len(tcp) != 3 or not all(
                map(math.isfinite, (*stamps, *tcp, *scores))):
            raise ValueError("Invalid scores or synchronized pregrasp sample")
        if self.records and (any(new-old < MIN_SPACING_NS for new, old in zip(stamps, self.records[-1]["stamps"])) or
                             math.dist(tcp, self.records[0]["tcp"]) > TCP_DRIFT_M):
            raise RuntimeError("Fresh, stationary pregrasp observation unavailable")
        legal = sorted(ALLOWED["pregrasp"], key=lambda action: scores[action], reverse=True)
        candidate = legal[0]
        margin = float(scores[legal[0]]-scores[legal[1]])
        gap = float(max(scores)-scores[candidate])
        usable = raw_action in (*ALLOWED["pregrasp"], Action.CLOSE) and margin >= self.min_margin and gap <= MAX_RAW_GAP
        record = dict(stamps=list(stamps), tcp=list(tcp), raw=raw_action.name, legal=candidate.name,
                      legal_margin=margin, raw_gap=gap, usable=usable)
        self.records.append(record)
        # Consecutive, independently stamped support is required; no stale vote can authorize a move.
        if len(self.records) > 1 and usable and self.records[-2]["usable"] and self.records[-2]["legal"] == candidate.name:
            return candidate
        return None
