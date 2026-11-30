"""Choose one bounded observation action after a native pregrasp veto."""

from contextlib import contextmanager
import math
import time

import numpy as np

from .orchard_pregrasp_fit import SECONDS_COST
from .orchard_pregrasp_pairs import CHOICES, WAIT_RESERVE_S
from .orchard_phase_probe import MAX_SIM_NS, MAX_WALL_NS, MIN_SPACING_NS, RETRACTION_M, agree
from .orchard_factorized_schedule import installed, join_clock


ROLES = ("native", "stay", "retreat", "learned")
RESTORED_FRAME_S = 1.4
MANAGEMENT_RESERVE_S = .25
VOTE_MARGIN = .12


def trigger(action, margin):
    if not math.isfinite(margin) or margin < 0.:
        raise ValueError("Invalid native score margin")
    if action == "CLOSE":
        return "premature_close" if margin >= VOTE_MARGIN else "low_margin_close"
    if action in ("LEFT", "RIGHT", "ADVANCE") and margin < VOTE_MARGIN:
        return "low_margin_pregrasp"
    return None


def timing_reserve(scored):
    dev = [r for r in scored["rows"] if r["fold"] in ("train", "calibration")]
    if not dev:
        raise ValueError("An independent development set is required for retry cost bounds")
    overhead = {}
    for a in CHOICES:
        records = [r["options"][a] for r in dev]
        padding = max(o["measured_s"]-o["planned_s"] for o in records)
        inference = max(sum(v["latency_ms"] for v in o["votes"])*.001 for o in records)
        overhead[a] = math.ceil(10.*(max(0., padding)+inference+MANAGEMENT_RESERVE_S))*.1
    return overhead


def select(role, choices, probabilities):
    """Do not let a promising but uncertified choice escape the measured envelope."""
    if role in CHOICES:
        return role if choices.get(role, {}).get("admitted") else "stop"
    if role != "learned" or set(probabilities) != set(CHOICES) or any(
            not math.isfinite(v) or not 0. <= v <= 1. for v in probabilities.values()):
        raise ValueError("A learned decision requires both signed observation probabilities")
    values = [(probabilities[a]-SECONDS_COST*choices[a]["planned_s"], i, a)
              for i, a in enumerate(CHOICES) if choices.get(a, {}).get("admitted")]
    best = max(values, default=(0., 0, "stop"), key=lambda v: (v[0], -v[1]))
    return best[2] if best[0] > 0. else "stop"


def timely(start, now, wall, reserve_s=0.):
    return (0 <= now-start <= MAX_SIM_NS and 0 <= wall <= MAX_WALL_NS and
            math.isfinite(reserve_s) and reserve_s >= 0. and
            now-start+math.ceil(reserve_s*1e9) <= MAX_SIM_NS)


def wrap(base, role, overhead, value):
    from agribot_hil_apple.harvest import pose
    from rclpy import spin_once
    from task_vla_wire import Action

    from .chain_oracle import finish_state
    from .contact_protocol import OPEN_M
    from .contact_trial import socket
    from .orchard_deadline_harvest import plan_duration
    from .stem_match_plan import pose_gap

    class PhaseGate(base):
        def retry_clock(self, image):
            arm = self.arm
            clock = join_clock(image, lambda: arm.get_clock().now().nanoseconds,
                               lambda: spin_once(arm, timeout_sec=.008))
            if not clock["accepted"]:
                raise RuntimeError("The observation is not current in the real simulation clock")
            return clock

        def retry_tick(self, reserve=0.):
            arm = self.arm
            now = arm.get_clock().now().nanoseconds
            if not timely(self.retry_stamp, now, time.monotonic_ns()-self.retry_wall, reserve):
                raise RuntimeError("The pregrasp observation budget has expired")
            if (self.phase != "pregrasp" or not arm.parking_engaged or self.close_stamp is not None or
                    arm.report.get("held_fruit") or arm.report.get("harvested") or
                    max(abs(v-1.)*OPEN_M for v in arm.opening()) > .0004):
                raise RuntimeError("Reobservation requires a parked open arm on the original fruit")
            return now

        def retry_view(self, step, tag, sample, goal):
            arm = self.arm
            images, state, wrist, overview = sample[:4]
            f = self.frame((step, tag, wrist, overview))
            clock = self.retry_clock(wrist)
            body = pose_gap(f["base"], self.retry_base)
            p, q = pose_gap(f["tcp"], goal)
            measured = arm.wait_observation()
            if (p > .0015 or q > .012 or body[0] > .004 or body[1] > .015 or
                    pose_gap(self.current(), f["tcp"])[0] > .0015 or
                    math.dist(socket(measured, self.model), self.retry_socket) > .001):
                raise RuntimeError("The new frame does not match the checked view and target")
            self.retry_tick()
            action, e = super().request_action(step, images, state, tag+"_phase_gate_vote")
            approval = dict(action=action.name, scores=e["scores"], margin=e["margin"], accepted=e["accepted"],
                        step=step, wrist_ns=wrist, overview_ns=overview, tcp=f["tcp"], base=f["base"],
                        raw=f["path"], encoded=str(arm.output_dir/e["model_input"]), clock=clock)
            arm.event("phase_gate_vote", **approval)
            self.retry_tick()
            return action, e, approval

        def retry_move(self, leg, label, reserve=0.):
            path, initial, target = leg
            start = self.retry_tick(plan_duration(path)+reserve)
            now, error = self._move_checked(path, initial, target[:3], target[3:], self.retry_base)
            end = self.retry_tick(reserve)
            self.arm.event("phase_gate_motion", leg=label, from_ns=start, to_ns=end, target=target.tolist(),
                           actual=now.tolist(), position_error_m=error)

        def request_action(self, step, images, state, suffix=""):
            saved = getattr(self, "retry_cache", None)
            if not suffix and saved and saved[:2] == (step, id(images)):
                self.retry_cache = None
                return saved[2:]
            return super().request_action(step, images, state, suffix)

        def observe(self, step, suffix="", after=None):
            ob = super().observe(step, suffix, after)
            if suffix or self.phase != "pregrasp" or self.recording or getattr(self, "retry_done", False):
                return ob
            arm = self.arm
            if arm.policy.metadata["min_margin"] != VOTE_MARGIN:
                raise RuntimeError("The native action margin changed")
            images, state, wrist, overview = ob[:4]
            action, e = super().request_action(step, images, state, "_phase_gate_initial")
            why = trigger(action.name, e["margin"])
            self.retry_cache = (step, id(images), action, e)
            if why is None:
                return ob
            self.retry_done = True
            origin = self.current()
            f = self.frame((step, suffix, wrist, overview))
            self.retry_base = f["base"]
            self.retry_socket = socket(arm.wait_observation(), self.model)
            self.retry_wall = time.monotonic_ns()
            self.retry_stamp = wrist
            clock = self.retry_clock(wrist)
            expected = np.asarray(self.direction, dtype=float)
            arm.event("phase_gate_trigger", reason=why, step=step, model=self.model, wrist_ns=wrist,
                      overview_ns=overview, action=action.name, accepted=e["accepted"], margin=e["margin"],
                      scores=e["scores"], raw=f["path"], encoded=str(arm.output_dir/e["model_input"]),
                      origin=origin.tolist(), body=self.retry_base, axis=expected.tolist(), clock=clock)
            self.retry_tick()
            if pose_gap(origin, f["tcp"])[0] > .0015 or not self.paper_chain.checks.valid(arm.state()).valid:
                raise RuntimeError("The original pregrasp pose is not stationary and collision-clear")
            aim = origin.copy()
            aim[:3] -= RETRACTION_M*expected
            choices = {"stay": dict(planned_s=WAIT_RESERVE_S, motion_s=0.)}
            legs = None
            try:
                start = arm.state()
                out = arm.cartesian(start, pose(aim[:3], aim[3:]))
                at_aim = finish_state(out, start)
                inward = arm.cartesian(at_aim, pose(origin[:3], origin[3:]))
                legs = ((out, start, aim), (inward, at_aim, origin))
                move_s = plan_duration(out)+plan_duration(inward)
                choices["retreat"] = dict(planned_s=WAIT_RESERVE_S+move_s, motion_s=move_s)
            except RuntimeError as error:
                arm.event("phase_gate_plan_veto", option="retreat", reason=str(error))
            now, wall = arm.get_clock().now().nanoseconds, time.monotonic_ns()-self.retry_wall
            for a, row in choices.items():
                row["reserve_s"] = row["planned_s"]+overhead[a]+RESTORED_FRAME_S
                row["admitted"] = timely(wrist, now, wall, row["reserve_s"])
            probs = dict(zip(CHOICES, value.predict(dict(first=e, initial=dict(path=f["path"]))).tolist(),
                             strict=True)) if value is not None else {}
            chosen = select(role, choices, probs)
            arm.event("phase_gate_choice", role=role, choices=choices, probabilities=probs, action=chosen,
                      initial_ns=wrist, now_ns=now, elapsed_wall_ns=wall)
            if chosen == "stop":
                self.retry_cache = None
                raise RuntimeError("No admitted observation choice had sufficient value and time")
            goal = origin
            if chosen == "retreat":
                goal = aim
                self.retry_move(legs[0], "out", plan_duration(legs[1][0])+RESTORED_FRAME_S)
            votes = []
            last = ob
            for i in range(2):
                tag = f"_phase_gate_probe_{i}"
                last = super().observe(step, tag, after=tuple(t+MIN_SPACING_NS-1 for t in last[2:4]))
                action, e, vote = self.retry_view(step, tag, last, goal)
                votes.append(vote)
            good = agree(votes, VOTE_MARGIN)
            arm.event("phase_gate_agreement", approved=good, stamps_ns=[v["wrist_ns"] for v in votes])
            if chosen == "retreat":
                self.retry_move(legs[1], "return", RESTORED_FRAME_S if good else 0.)
            if not good:
                raise RuntimeError("The chosen fresh views did not produce two native ADVANCE approvals")
            restored = super().observe(step, "_phase_gate_restored", after=last[2:4])
            canonical = self.frame(self.approach_frame)
            restore_clock = self.retry_clock(restored[2])
            now = self.retry_tick()
            if (pose_gap(origin, canonical["tcp"])[0] > .0015 or pose_gap(origin, canonical["tcp"])[1] > .012 or
                    pose_gap(self.retry_base, canonical["base"])[0] > .004 or
                    pose_gap(self.retry_base, canonical["base"])[1] > .015 or
                    math.dist(socket(arm.wait_observation(), self.model), self.retry_socket) > .001):
                raise RuntimeError("The new canonical frame did not return to the same target and checked pose")
            arm.event("phase_gate_resumed", source_stamp_ns=last[2], canonical_stamp_ns=restored[2],
                      raw=canonical["path"], clock=restore_clock, deadline_ns=wrist+MAX_SIM_NS,
                      original_ns=wrist, granted_ns=now)
            # The two votes authorize only ADVANCE through the original downstream guards.
            # Return their actual timestamps; keep the separate new canonical frame for geometry.
            self.retry_cache = (step, id(last[0]), Action.ADVANCE, e)
            return last

    return PhaseGate


@contextmanager
def enabled(role, overhead, value=None):
    from . import orchard_deadline_harvest

    with installed("combined"):
        if role == "native":
            yield
            return
        original = orchard_deadline_harvest.bridge
        orchard_deadline_harvest.bridge = lambda base, cfg: wrap(original(base, cfg), role, overhead, value)
        try:
            yield
        finally:
            orchard_deadline_harvest.bridge = original
