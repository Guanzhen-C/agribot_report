"""Log, but optionally do not veto, native collision findings in a private Gazebo assay."""

import argparse
from collections import Counter
from copy import copy
import os
from pathlib import Path
from unittest.mock import patch

from ..continuous_joint_observation import MODES
from . import continuous_joint_live as joint, continuous_orchard_live as live
from .approach_capture import fingerprints
from .joint_stations import read, save


SERVICE = "/check_state_validity"
ENFORCE, OBSERVE_ONLY = "enforce", "observe_only"


def private_simulator(arm=None):
    if ((os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("97", "1")
            or os.environ.get("ROS_DISCOVERY_SERVER")):
        raise RuntimeError("Collision diagnostic requires the private localhost Gazebo domain 97")
    if arm is not None and (arm.report.get("physical_can") is not False or not arm.parking_engaged
                            or arm.get_parameter("use_sim_time").value is not True):
        raise RuntimeError("Collision diagnostic requires a parked simulated arm, not HIL or hardware")


class CollisionChecks:
    def __init__(self, call, scope_check, mode):
        if mode not in (ENFORCE, OBSERVE_ONLY):
            raise ValueError("Unknown collision mode")
        self.native_call, self.scope_check, self.mode = call, scope_check, mode
        self.queried, self.invalid = 0, []

    def __call__(self, service, kind, request, timeout=20.):
        if service != SERVICE:
            return self.native_call(service, kind, request, timeout=timeout)
        self.scope_check()
        response = self.native_call(service, kind, request, timeout=timeout)
        self.queried += 1
        if response.valid:
            return response
        contacts = [dict(body_1=c.contact_body_1, body_2=c.contact_body_2, depth_m=c.depth,
                         body_type_1=c.body_type_1, body_type_2=c.body_type_2) for c in response.contacts]
        constraint_failed = any(not c.result for c in response.constraint_result)
        observed = self.mode == OBSERVE_ONLY and bool(contacts) and not constraint_failed
        self.invalid.append(dict(query=self.queried, contact_pairs=contacts, constraint_failed=constraint_failed,
                                 collision_veto_skipped=observed, joints=list(request.robot_state.joint_state.position)))
        if not observed:
            return response
        # Preserve the real response; only this local motion caller sees the diagnostic override.
        result = copy(response)
        result.valid = True
        return result


def summarize(root):
    proof = root / "joint_state_trial.json"
    result = read(proof)
    docs = sorted(root.glob("chunk_????_moveit_validity.json"))
    reports = [read(doc) for doc in docs]
    skipped = [(report["chunk"], row) for report in reports for row in report["invalid"] if row["collision_veto_skipped"]]
    pairs = Counter(" / ".join(sorted((pair["body_1"], pair["body_2"])))
                    for _, row in skipped for pair in row["contact_pairs"])
    if skipped:
        name, row = skipped[0]
        first = dict(chunk=name, **row)
    else:
        first = None
    return dict(trial=result, collision_queries=sum(row["queries"] for row in reports),
                collision_vetoes_skipped=len(skipped), chunks_with_skipped_veto=len({name for name, _ in skipped}),
                first_skipped=first, predicted_collision_pairs=dict(pairs),
                scope="Collision-veto diagnostic only; never evidence of a collision-safe policy or hardware trial.",
                inputs=fingerprints([proof, root / "stem_trace.jsonl", *docs]))


def run(args):
    private_simulator()
    dispatch, emit = live.dispatch, live.save

    def inspect(arm, plant, predict, bounds, previous, record):
        checks = CollisionChecks(arm.call, lambda: private_simulator(arm), args.collision_mode)
        try:
            with patch.object(arm, "call", checks):
                return dispatch(arm, plant, predict, bounds, previous, record)
        finally:
            save(record.with_name(record.stem + "_moveit_validity.json"),
                 dict(chunk=record.stem, mode=args.collision_mode, queries=checks.queried, invalid=checks.invalid))

    def signed(path, data):
        if path.name == "protocol.json":
            data |= dict(inputs=data["inputs"] | fingerprints([Path(__file__)]),
                         moveit_collision_mode=args.collision_mode, gazebo_physical_contacts_unchanged=True,
                         collision_scope="Model candidate and dispatch checks only; joint limits, IK, time and FK remain enforced.")
        return emit(path, data)

    with patch.object(live, "dispatch", inspect), patch.object(live, "save", signed):
        joint.run(args)
    save(args.output / "collision_diagnostic.json", summarize(args.output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "bench", "fit", "fixed-plugin", "output"):
        p.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--mode", choices=MODES, required=True)
    p.add_argument("--collision-mode", choices=(ENFORCE, OBSERVE_ONLY), default=ENFORCE)
    p.add_argument("--chunks", type=int, choices=range(1, 129), default=128, metavar="1..128")
    run(p.parse_args())
