"""Collect original-orchard fourth-axis recovery data under unchanged collision checks."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import least_squares

from ..continuous_chunk import MAX_JOINT_AGE_NS
from ..continuous_dataset import age_allowed
from ..continuous_joint_observation import index_frames
from ..native_joint_chunk import NativeChunk
from . import collect_staged_wrist_reserve as registered
from .approach_capture import fingerprints
from .joint_stations import read


SCHEMA = "original-physical-staged-fourth-axis-recovery-v1"
AXIS = 3
FREE = np.array([0, 1, 2, 4, 5])
pinch = registered.pinch


def candidates(arm, rows, fruit, grip):
    bank = []
    for tick, row in rows.items():
        q = np.asarray(row["measured_joints"])
        distance = np.linalg.norm(np.asarray(row["measured"][:3])-fruit)
        phase = (q[AXIS]+np.pi)%(2*np.pi)-np.pi
        if (not .065 <= distance <= .320 or not .25 <= abs(phase) <= 1.12 or
                not 650_000_000 <= grip-tick <= 13_500_000_000 or q[-2:].sum() < .015 or
                not age_allowed(row, "feedback_ns", MAX_JOINT_AGE_NS) or registered.gap(q, arm).min() < .035):
            continue
        bank.append((abs(distance-.12) + .18*abs(abs(phase)-.50), tick, q, int(-np.sign(phase))))
    for _, tick, q, sign in sorted(bank, key=lambda x: (x[0], x[1]))[:25]:
        tip, R = arm.pose(q[:6])
        choices = []
        for reserve, offset in ((.050, .008), (.037, -.008), (.067, .010)):
            stage = q[:6].copy()
            stage[AXIS] = arm.upper[AXIS]-reserve if sign > 0 else arm.lower[AXIS]+reserve
            goal = tip + R.apply([offset, 0., 0.])

            def residual(raw):
                candidate = stage.copy()
                candidate[FREE] = raw
                xyz, _ = arm.pose(candidate)
                return np.r_[xyz-goal, .017*(raw-stage[FREE])]

            low = np.maximum(arm.lower[FREE]+.024, stage[FREE]-.28)
            high = np.minimum(arm.upper[FREE]-.024, stage[FREE]+.28)
            fit = least_squares(residual, stage[FREE], bounds=(low, high), max_nfev=50)
            stage[FREE] = fit.x
            actual, roll = arm.pose(stage)
            spin = (R.inv()*roll).magnitude()
            displacement = R.inv().apply(actual-tip)
            if (not .005 <= np.linalg.norm(displacement) < .016 or not .27 <= spin <= 1.12 or
                    np.linalg.norm(actual-fruit) < .055 or registered.gap(stage, arm).min() < .023):
                continue
            choices.append(dict(joints=stage.tolist(), offset_m=float(displacement[0]),
                displacement_m=displacement.tolist(), roll_deg=float(np.degrees(spin)*sign),
                wrist_margin_mrad=1000.*reserve))
        if choices:
            return tick, q, choices
    raise ValueError("No bounded pre-contact fourth-axis start from this real teacher tape")


def register(a):
    old = registered.save

    def capture(path, document):
        if path.name == "protocol.json":
            document |= dict(joint_axis=4, inputs=document["inputs"] | fingerprints([Path(__file__)]),
                             tasks=[r | {"key": r["site"]+"_fourth_reserve"} for r in document["tasks"]])
        return old(path, document)

    with (patch.object(registered, "variants", candidates), patch.object(registered, "SCHEMA", SCHEMA),
          patch.object(registered, "save", capture)):
        registered.register(a)


def worker(a):
    frozen = read(a.root/"protocol.json")
    if frozen.get("joint_axis") != 4 or frozen.get("reserve_schema") != SCHEMA:
        raise ValueError("Require the signed fourth-axis training roster")
    verify = pinch.visited.verify

    def measured(folder, case):
        outcome = verify(folder, case)
        arm = NativeChunk(folder/"scene/vehicle.urdf").arm
        begin, finish = [folder/x for x in ("visited_stage.json", "joint_pose_correction.json")]
        a0, b = read(begin), read(finish)
        start, end = a0["ready_ns"], b["stamp_ns"]
        initial = registered.gap(a0["joints"], arm)
        final = registered.gap(b["terminal_joints"], arm)
        track = Path(outcome["episode"])/"samples.jsonl"
        states = [r["measured_joints"] for t, r in index_frames(track).items() if start <= t <= end]
        if (len(states) < 4 or not .022 <= initial[AXIS] < .086 or final[AXIS]-initial[AXIS] < .12 or
                min(initial.min(), final.min(), registered.gap(states, arm).min()) < .020):
            raise ValueError("Require measured fourth-axis recovery without violating any original joint reserve")
        signed = outcome["signed"] | fingerprints([begin, finish, track, Path(__file__)])
        return outcome | dict(signed=signed, original_joint_reserve=dict(schema=SCHEMA, joint=4,
            start_ns=start, end_ns=end, start_rad=float(initial[AXIS]), end_rad=float(final[AXIS]),
            observed_min_rad=float(registered.gap(states, arm).min()), axis_samples=len(states)))

    with patch.object(pinch.visited, "verify", measured):
        pinch.worker(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("register", "worker", "campaign"))
    for k in ("root", "manifest", "observer", "fixed-plugin", "urdf"):
        p.add_argument("--"+k, type=lambda s: Path(s).resolve(), required=k == "root")
    p.add_argument("--proof", action="append", type=lambda s: Path(s).resolve(), default=[])
    p.add_argument("--key")
    a = p.parse_args()
    if a.mode == "campaign":
        with patch.object(pinch, "__spec__", __spec__):
            pinch.campaign(a)
    else:
        (register if a.mode == "register" else worker)(a)
