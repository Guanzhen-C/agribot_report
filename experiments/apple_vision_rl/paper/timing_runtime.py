"""Opt-in movement evidence for the local simulated VLA approach study."""

from pathlib import Path

import numpy as np

from task_vla_rollout import WholePick
from task_vla_wire import ALLOWED
from .catalog import file_hash
from .timing_cues import TimingVotes, displacement, distance_rule, measure, rerank


class TimingWholePick(WholePick):
    def __init__(self, arm, requested, side, directory, config):
        if config["variant"] == "progress_supervised":
            path = Path(config["head"])
            if file_hash(path) != config["head_sha256"]:
                raise ValueError("Timing study checkpoint changed after configuration")
            self.head = TimingVotes(path)
        elif config["variant"] == "distance_rule":
            self.head = None
        else:
            raise ValueError("Invalid simulated timing comparison")
        super().__init__(arm, requested, side, directory)
        self.variant = config["variant"]
        self.first = self.last = self.current = None

    def observe(self, step, suffix="", after=None):
        observation = super().observe(step, suffix, after)
        images, state, wrist_stamp, overview_stamp, observed, _ = observation
        self.current = None
        if (self.phase not in ("pregrasp", "at_stem") or self.recording or not self.arm.parking_engaged or
                self.visual_target is None or self.model is None or self.paper_chain is None):
            return observation
        base = np.asarray(observed["base_in_world"], dtype=float)
        if not np.isfinite(base).all():
            return observation
        frame = measure(images, state)
        if self.first is None:
            if self.phase != "pregrasp":
                return observation
            self.first = (frame, base)
        else:
            anchor_pose = self.first[1]
            if (wrist_stamp <= self.last[1] or overview_stamp < self.last[2] or
                    np.linalg.norm(base[:3]-anchor_pose[:3]) > .008 or abs(base[3:]@anchor_pose[3:]) < .9999):
                return observation
        previous = frame if self.last is None else self.last[0]
        self.current = (frame, previous, self.first[0], wrist_stamp, overview_stamp)
        self.last = (frame, wrist_stamp, overview_stamp)
        return observation

    def request_action(self, step, images, state, suffix=""):
        action, evidence = super().request_action(step, images, state, suffix)
        if self.current is None or (evidence["accepted"] and action in ALLOWED[self.phase]):
            return action, evidence
        current, previous, anchor, wrist_stamp, overview_stamp = self.current
        checked = distance_rule(current, anchor)
        choice, votes = (checked, []) if self.head is None else self.head(current, previous, anchor)
        updated = rerank(self.phase, evidence["scores"], choice, checked)
        minimum = self.arm.policy.metadata["min_margin"]
        accepted = updated is not None and updated["margin"] >= minimum
        along, across, alignment = displacement(current, anchor)
        self.arm.event("paper_approach_timing", step=step, suffix=suffix, variant=self.variant, stage=self.phase,
            native_action=action.name, native_margin=evidence["margin"], motion_along_m=along,
            motion_across_m=across, tool_axis_alignment=alignment, normalized_opening=current.opening.tolist(),
            wrist_stamp_ns=wrist_stamp, overview_stamp_ns=overview_stamp, ensemble=votes,
            proposal=None if choice is None else choice.name, confirmation=None if checked is None else checked.name,
            authorized=accepted, margin_after=updated["margin"] if accepted else None)
        if not accepted:
            return action, evidence
        return updated["action"], dict(evidence, accepted=True, native_scores=evidence["scores"],
            native_action=action.name, native_margin=evidence["margin"], margin=updated["margin"],
            scores=updated["scores"], decision="checked-approach-"+self.variant)
