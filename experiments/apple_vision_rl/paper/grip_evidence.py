"""Index synchronized raw sensors and physical contact around each recorded grasp."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np

from task_vla_wire import Action
from .arrival_error import residual
from .catalog import file_hash
from .grip_capture import SCHEMA
from .joint_stations import read, save


KINDS = (Action.ADVANCE, Action.CLOSE, Action.DETACH)


def preceding_frames(run, result):
    h = run / "harvest.json"
    with np.load(result["data"], allow_pickle=False) as demo:
        actions, states = demo["actions"], demo["state"]
    close, = np.flatnonzero(actions == Action.CLOSE)
    if close < 1 or close+1 >= len(actions) or tuple(actions[close-1:close+2]) != KINDS:
        raise ValueError("Boundary samples are not contiguous measured expert actions")
    events = read(h)["events"]
    rows = []
    for i in range(int(close)-1, int(close)+2):
        planned, = [(row, e) for row, e in enumerate(events) if e["event"] == "task_policy_step" and e["step"] == i]
        index, event = planned
        if not event["accepted"] or event["action"] != Action(actions[i]).name:
            raise ValueError("Measured action log differs from indexed demonstration")
        raw = run / "whole_task/raw" / f"step_{i:02d}.npz"
        with np.load(raw, allow_pickle=False) as frame:
            rgb, depth, overview = frame["wrist_rgb"], frame["wrist_depth_m"], frame["overview_rgb"]
            clocks = {key: int(frame[key].item()) for key in ("wrist_rgb_stamp_ns", "depth_stamp_ns", "overview_stamp_ns")}
            joints, base, tcp = (frame[key].tolist() for key in ("joint_positions", "base_in_world", "tcp_in_base"))
        if (rgb.shape != (480, 640, 3) or overview.shape != rgb.shape or depth.shape != rgb.shape[:2] or
                not len(joints) == 8 or not np.isfinite([*joints, *base, *tcp]).all()):
            raise ValueError("Invalid synchronized arm capture")
        stamp = clocks["depth_stamp_ns"]
        if (stamp != event["wrist_stamp_ns"] or clocks["overview_stamp_ns"] != event["overview_stamp_ns"] or
                abs(clocks["wrist_rgb_stamp_ns"]-stamp) > 25_000_000 or abs(clocks["overview_stamp_ns"]-stamp) > 160_000_000 or
                rows and stamp <= rows[-1]["clock_ns"]["depth_stamp_ns"]):
            raise ValueError("The native depth, RGB and overview clocks are not aligned with the executed action record")
        rows.append(dict(action=event["action"], phase=event["guard_state"], step=i, event_index=index, raw=str(raw),
                         sha256=file_hash(raw), clock_ns=clocks, base_in_world=base, tcp_in_base=tcp,
                         joint_positions=joints, physical_contact_feature=float(states[i, 21]),
                         finite_depth_pixels=int(np.isfinite(depth).sum())))
    witnesses = [(i, e) for i, e in enumerate(events) if e["event"] == "stem_contacts_confirmed"
                 and rows[1]["event_index"] < i < rows[2]["event_index"]]
    if not witnesses:
        raise ValueError("The gripper log has no contact witness at the measured action boundary")
    index, record = witnesses[0]
    if any(not record["contacts"].get(k) for k in ("1", "2")):
        raise ValueError("There is no bilateral stem contact between the recorded close and detach observations")
    return dict(steps=rows, contact=dict(event_index=index, sim_time=record["sim_time"], model=record["model"],
           per_finger={k: len(record["contacts"][k]) for k in ("1", "2")}), log=str(h), log_sha256=file_hash(h))


def run(args):
    protocol = args.capture / "protocol.json"
    frozen = read(protocol)
    if frozen["schema"] != SCHEMA:
        raise ValueError("Use the measured grip capture cohort")
    measurements, excluded = [], []
    for job in frozen["rows"]:
        if job["split"] == "test":
            continue
        path = args.capture / "teacher/records" / f"{job['id']}.json"
        result = read(path)
        if result["job"] != job:
            raise ValueError("Recorded park does not belong to the declared split")
        if result["status"] != "accepted":
            excluded.append(dict(id=job["id"], split=job["split"], reason=result.get("reason")))
            continue
        if file_hash(Path(result["data"])) != result["data_sha256"]:
            raise ValueError("Demonstration changed since the recorded physical verification")
        evidence = preceding_frames(Path(result["episode"]), result)
        shift = residual(result["actual_base_in_world"], evidence["steps"][-1]["base_in_world"])
        measurements.append(dict(site=job["site"], tree=job["tree"], split=job["split"], id=job["id"],
                                 parked_drift_m=math.hypot(*shift[:2]), **evidence))
    save(args.output, dict(capture_sha256=file_hash(protocol), accepted=measurements, rejected=excluded,
         scope="Gazebo camera and bilateral simulated-contact records, not deployment tactile data."))
    print(json.dumps(dict(verified_episodes=dict(Counter(r["split"] for r in measurements)),
                          verified_boundary_frames=sum(len(r["steps"]) for r in measurements))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
