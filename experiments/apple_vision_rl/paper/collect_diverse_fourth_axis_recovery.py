"""Register more original four-camera fourth-axis teaching poses before any movement."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import least_squares

from ..continuous_chunk import MAX_JOINT_AGE_NS
from ..continuous_dataset import age_allowed
from . import collect_staged_fourth_axis_reserve as stock
from .approach_capture import fingerprints


OFFSETS = ((0., .009, 0.), (0., -.009, 0.), (.008, 0., 0.), (-.008, 0., 0.))


def variants(arm, rows, fruit, grip):
    ranked = []
    for tick, row in rows.items():
        q = np.asarray(row["measured_joints"])
        distance = np.linalg.norm(np.asarray(row["measured"][:3]) - fruit)
        phase = (q[stock.AXIS]+np.pi) % (2*np.pi) - np.pi
        if (not .065 <= distance <= .385 or not .26 <= abs(phase) <= 1.42 or
                not 450_000_000 <= grip-tick <= 21_000_000_000 or q[-2:].sum() < .015 or
                not age_allowed(row, "feedback_ns", MAX_JOINT_AGE_NS) or
                stock.registered.gap(q, arm).min() < .035):
            continue
        cost = abs(distance-.145) + .13*abs(abs(phase)-.55)
        ranked.append((cost, tick, q, int(-np.sign(phase))))
    evaluated = []
    for _, tick, q, sign in sorted(ranked, key=lambda r: (r[0], r[1])):
        if any(abs(tick-other) < 360_000_000 for other in evaluated):
            continue
        evaluated.append(tick)
        if len(evaluated) > 18:
            break
        tip, direction = arm.pose(q[:6])
        choices = []
        for reserve in (.062, .048, .038):
            center = q[:6].copy()
            center[stock.AXIS] = arm.upper[stock.AXIS]-reserve if sign > 0 else arm.lower[stock.AXIS]+reserve
            low = np.maximum(arm.lower[stock.FREE]+.026, center[stock.FREE]-.35)
            high = np.minimum(arm.upper[stock.FREE]-.026, center[stock.FREE]+.35)
            if np.any(low >= high):
                continue
            for delta in OFFSETS:
                goal = tip + direction.apply(delta)

                def residual(raw):
                    evaluated_pose = center.copy()
                    evaluated_pose[stock.FREE] = raw
                    xyz, _ = arm.pose(evaluated_pose)
                    return np.r_[xyz-goal, .015*(raw-center[stock.FREE])]

                solution = least_squares(residual, np.clip(center[stock.FREE], low, high),
                                         bounds=(low, high), max_nfev=40)
                pose = center.copy()
                pose[stock.FREE] = solution.x
                position, attitude = arm.pose(pose)
                displacement = direction.inv().apply(position-tip)
                spin = (direction.inv()*attitude).magnitude()
                if (not .006 <= np.linalg.norm(displacement) <= .014 or not .28 <= spin <= 1.10 or
                        np.linalg.norm(position-fruit) < .055 or stock.registered.gap(pose, arm).min() < .025):
                    continue
                choices.append(dict(joints=pose.tolist(), offset_m=float(displacement[0]),
                    roll_deg=float(np.degrees(spin)*sign), displacement_m=displacement.tolist(),
                    wrist_margin_mrad=1000.*reserve))
        if choices:
            return tick, q, choices
    raise ValueError("No spatially distinct original pre-contact recovery pose survived geometry checks")


def register(args):
    write = stock.registered.save

    def signed(path, document):
        if path.name == "protocol.json":
            document |= dict(inputs=document["inputs"] | fingerprints([Path(__file__)]),
                             staged_lateral_options=len(OFFSETS))
        return write(path, document)

    with patch.object(stock, "candidates", variants), patch.object(stock.registered, "save", signed):
        stock.register(args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("register", "worker", "campaign"))
    for key in ("root", "manifest", "observer", "fixed-plugin", "urdf"):
        p.add_argument("--"+key, type=lambda s: Path(s).resolve(), required=key == "root")
    p.add_argument("--proof", action="append", type=lambda s: Path(s).resolve(), default=[])
    p.add_argument("--key")
    a = p.parse_args()
    if a.mode == "campaign":
        with patch.object(stock.pinch, "__spec__", __spec__):
            stock.pinch.campaign(a)
    else:
        (register if a.mode == "register" else stock.worker)(a)
