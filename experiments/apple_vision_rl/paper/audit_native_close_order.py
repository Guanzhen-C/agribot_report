"""Align real VLA jaw publications and Gazebo contact buckets after handoff."""

import argparse
from bisect import bisect_right
import json
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


NARROW_M = .003
JAW_NAMES = ["manipulator_finger_joint1", "manipulator_finger_joint2"]
NS = 1_000_000_000


def read_lines(path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def publications(records, start_ns):
    issued = []
    for r in records:
        start = r["sim_time_ns"]
        names = r["joint_names"]
        if start <= start_ns or not all(j in names for j in JAW_NAMES):
            continue
        indices = [names.index(j) for j in JAW_NAMES]
        jaw = np.asarray(r["positions"], dtype=float)[:, indices]
        delays = np.asarray(r["delays_sec"], dtype=float)
        if (len(jaw) != len(delays) or not len(jaw) or not np.isfinite(jaw).all()
                or not np.isfinite(delays).all() or (delays < 0.).any()):
            raise ValueError("A recorded command has invalid joint or time samples")
        offsets = np.r_[0., np.cumsum(delays[:-1])]
        width = jaw.sum(axis=1)
        crossings = np.flatnonzero(width[0] - width >= NARROW_M)
        issued.append(dict(published_ns=start, end_ns=start + round(offsets[-1]*NS),
                           min_requested_gap_mm=float(width.min()*1000.),
                           first_3mm_close_setpoint_ns=start + round(offsets[crossings[0]]*NS) if len(crossings) else None))
    stamps = [r["published_ns"] for r in issued]
    if not issued or stamps != sorted(set(stamps)):
        raise ValueError("Need strictly ordered gripper commands")
    return issued


def classify(pairs, fruit):
    result = set()
    for a, b, count in pairs:
        if count <= 0:
            raise ValueError("A contact bucket cannot have a nonpositive count")
        for pad, obj in ((a, b), (b, a)):
            kind = {fruit+"::fruit::fruit_body": "body", fruit+"::fruit::grasp_stem": "stem"}.get(obj)
            if kind:
                for side, i in (("left", 1), ("right", 2)):
                    if pad == f"hil_ackermann::manipulator_finger{i}::stem_soft_pad_collision":
                        result.add(f"{side}_{kind}")
    if {"left_stem", "right_stem"} <= result:
        result.add("both_stem_in_bucket")
    return result


def align(raw, issued, fruit, start_ns):
    contacts, counts = {}, {}
    previous = 0
    pub_start = [r["published_ns"] for r in issued]
    for r in raw:
        stamp = round(r["sim_s"]*NS)
        if stamp <= previous:
            raise ValueError("The simulator contact bucket times must increase")
        if stamp > start_ns:
            if stamp - previous > 30_000_000:
                raise ValueError("A gap in the contact recording prevents ordering claims")
            for k in classify(r["contacts"], fruit):
                counts[k] = counts.get(k, 0) + 1
                if k not in contacts:
                    i = bisect_right(pub_start, stamp) - 1
                    source = issued[i] if i >= 0 else None
                    contacts[k] = dict(after_ns=previous, by_ns=stamp,
                        measured_gap_mm=float(sum(r["jaw_m"])*1000.),
                        last_publication_ns=source["published_ns"] if source else None,
                        after_last_setpoint=previous >= source["end_ns"] if source else None)
        previous = stamp
    return contacts, counts


def summarize(root, anchor, simulated_policy):
    handoff = root/"handoff.json"
    commands, raw, physics = (root/p for p in ("arm_commands.jsonl", "native_gripper_contact.jsonl", "stem_trace.jsonl"))
    doc = read(anchor)
    events = read_lines(physics)
    if simulated_policy:
        stage = read(handoff)
        receipt = read(root/"verified_after_handoff.json")
        if doc["site"] != stage["seed"]["site"] or receipt["actions_verified"] != doc["action_chunks_issued"]:
            raise ValueError("Use the independently verified executing VLA case")
        # The fruit name is for matching this completed test's archived contact rows only.
        mission = root/"scene/rdk/mission.json"
        target, = read(mission)["pickup_stops"][0]["target_models"]
        start = stage["boundary_ns"]
        extra = [handoff, root/"verified_after_handoff.json", mission]
    else:
        positive = root/"physical_pick.json"
        pick = read(positive)
        if (doc["site"] != pick["site"] or doc["break_sim_s"] != pick["break_event"]["sim_s"]
                or len(doc["tray_witnesses"]) < 5):
            raise ValueError("Teacher comparison requires a genuine finished pick and retained tray result")
        stage = root/"visited_stage.json"
        start, target, extra = read(stage)["ready_ns"], pick["model"], [positive, stage]
    active = publications(read_lines(commands), start)
    first_close = next((r for r in active if r["first_3mm_close_setpoint_ns"] is not None), None)
    contacts, counts = align(read_lines(raw), active, target, start)
    outcome = {k: [e["sim_s"] for e in events if e["event"] == k and e.get("fruit") == target]
               for k in ("established_grip", "break")}
    if simulated_policy and any(bool(outcome[k]) != doc[flag] for k, flag in (
            ("established_grip", "physically_gripped"), ("break", "physically_broken"))):
        raise ValueError("Native contact events and final VLA trial status disagree")
    if not simulated_policy and not all(outcome.values()):
        raise ValueError("Successful teacher must have native grip and break events")
    return dict(site=doc["site"], kind="vla_after_stage" if simulated_policy else "teacher",
                commands=active, first_close=first_close, first_contact=contacts, contact_buckets=counts,
                outcomes_sim_s=outcome, inputs=fingerprints([anchor, commands, raw, physics, *extra]))


def run(args):
    rows = [summarize(p, p/"joint_state_trial.json", True) for p in args.vla]
    rows += [summarize(p, p/"verified_perturbed_to_tray.json", False) for p in args.teacher]
    pins = fingerprints([Path(__file__)])
    for row in rows:
        pins.update(row.pop("inputs"))
    require_hashes(pins)
    save(args.output, dict(rows=rows, inputs=pins, scope="Offline sim-time comparison; contact ranges are buckets, "
        "not exact impact times. A shared bucket is not proof of sustained opposing grip. "
        "The 3 mm command threshold separates substantial closure from small aperture changes; it is not a veto or a pass criterion."))
    print(json.dumps([{k: r[k] for k in ("site", "kind", "first_close", "first_contact", "outcomes_sim_s")} for r in rows]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("vla", "teacher"):
        p.add_argument("--"+key, action="append", type=lambda s: Path(s).resolve(), default=[])
    p.add_argument("--output", type=lambda s: Path(s).resolve(), required=True)
    run(p.parse_args())
