"""Measure pre-manipulation stop drift from paired Gazebo sensor receipts."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_contact_confirmation import SCHEMA
from .orchard_mobile_scout_evidence import command_receipts
from .orchard_preclose_contact_live import POLICIES


WHEELS = ("front_left", "front_right", "rear_left", "rear_right")
PARK_HEADING_RAD = .10  # The independent arm admission in full_local.LocalMission.arm_test.
COLORS = ("#1c7969", "#bf6a30", "#406da4")
STYLES = ("-", "--", ":")
LABELS = ("Contact learner", "Optical learner", "Calibrated geometry")


def records(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def yaw(pose):
    return float(Rotation.from_quat(pose[3:]).as_euler("xyz")[2])


def passive_window(rows, brake_s, end_s):
    passive = []
    for r in rows:
        stamp = r["sim_time_sec"]
        # The brake request uses the timestamp of the last permitted sample.
        if stamp <= brake_s:
            continue
        if stamp > end_s or r["permitted"] or r["drive_command"] != [0., 0.]:
            break
        if passive and not 0 < stamp-passive[-1]["sim_time_sec"] <= .19:
            raise ValueError("Post-brake telemetry is not a continuous independent window")
        passive.append(r)
    return passive


def wheel_evidence(root, start, stop):
    joints, contact = root / "brake_joints.jsonl", root / "base_contacts.jsonl"
    motors = [r for r in records(joints) if start <= r["sim_s"] <= stop]
    counts = {wheel: Counter() for wheel in WHEELS}
    for r in records(contact):
        if not start <= r["sim_ns"]/1e9 <= stop:
            continue
        name = r["topic"].rsplit("/", 1)[-1].removesuffix("_wheel_link")
        if name not in counts:
            continue
        counts[name]["measured"] += 1
        counts[name]["ground_pair"] += any(
            any("::ground_collision" in item for item in pair) for pair in r["pairs"])
    values = {}
    if motors:
        for i, name in enumerate(WHEELS):
            cap = [r["fmax_nm"][i] for r in motors]
            velocity = [abs(r["measured_radps"][i]) for r in motors]
            values[name] = dict(rows=len(motors), minimum_cap_nm=min(cap), maximum_cap_nm=max(cap),
                                target_is_zero=all(r["target_radps"][i] == 0. for r in motors),
                                median_abs_radps=float(np.median(velocity)),
                                q95_abs_radps=float(np.quantile(velocity, .95)),
                                contact=counts[name])
    return values, fingerprints([joints, contact])


def inspect(row, paths):
    out = Path(row["run"])
    result = {k: row[k] for k in ("id", "layout", "park_id", "policy", "error", "full", "contact", "decision_stage")}
    manifest, harvest, trace = (out / n for n in ("mission.json", "harvest.json", "nav_truth.jsonl"))
    result.update(ingress=None, coast=None, arm_parking=None)
    if not all(p.is_file() for p in (manifest, harvest, trace)):
        return result
    paths.update(fingerprints([manifest, harvest, trace]))
    mission, arm = read(manifest), read(harvest)["events"]
    events = mission["events"]
    park = mission["manifest"]["mobile_research"]["park"]
    brake = unique(events, "registered_arc_brake", phase="mobile_to_pickup")
    rest = unique(events, "fixed_world_station_rechecked", phase="mobile_to_pickup")
    arm_pose = unique(arm, "paper_parking_observed")
    if arm_pose:
        at = arm_pose["base_in_world"]
        signed_error = math.remainder(yaw(at)-park[2], math.tau)
        if abs(signed_error-arm_pose["yaw_error_rad"]) > 1e-9:
            raise ValueError("Heading witness must agree with the observed quaternion")
        result["arm_parking"] = dict(heading_error_rad=signed_error, xy_error_m=arm_pose["xy_error_m"],
                                     arm_gate_heading_limit_rad=PARK_HEADING_RAD,
                                     passes_heading=abs(signed_error) <= PARK_HEADING_RAD)
    if brake is None:
        return result
    start = brake["source_stamp_sec"]
    locked = unique(arm, "fixed_parking_pose_witness")
    end = min(start+5.5, locked["sim_time"] if locked else math.inf,
              arm_pose["sim_time"] if arm_pose else math.inf)
    passive = passive_window(records(trace), start, end)
    drive = command_receipts(trace, events)["mobile_to_pickup"]
    result["ingress"] = drive
    if not passive:
        return result
    measured = [(r["sim_time_sec"]-start, math.remainder(yaw(r["pose"])-park[2], math.tau), r["pose"][:2])
                for r in passive]
    wheels, hashes = wheel_evidence(out, passive[0]["sim_time_sec"], passive[-1]["sim_time_sec"])
    paths.update(hashes)
    result["coast"] = dict(samples=measured, initial_heading_error_rad=math.remainder(brake["yaw"]-park[2], math.tau),
        last_heading_error_rad=measured[-1][1], seconds=measured[-1][0], wheel_signals=wheels,
        independent_rest=rest["evidence"] if rest else None)
    return result


def render(rows, target):
    park_ids = list(dict.fromkeys(row["park_id"] for row in rows if row["coast"]))
    if not park_ids:
        return
    fig, axes = plt.subplots(math.ceil(len(park_ids)/2), min(2, len(park_ids)),
                             figsize=(10., 3.9*math.ceil(len(park_ids)/2)), squeeze=False)
    fig.subplots_adjust(bottom=.19, top=.88, wspace=.34, hspace=.60)
    for ax, park in zip(axes.flat, park_ids):
        cases = [r for r in rows if r["park_id"] == park and r["coast"]]
        ax.axhspan(-math.degrees(PARK_HEADING_RAD), math.degrees(PARK_HEADING_RAD),
                   color="#f0f3f7", zorder=0)
        for r in cases:
            t, heading, _ = zip(*r["coast"]["samples"], strict=True)
            index = POLICIES.index(r["policy"])
            ax.plot(t, np.rad2deg(heading), color=COLORS[index], linestyle=STYLES[index], linewidth=1.8)
        ax.set(xlabel="Simulator seconds after zero drive", ylabel="Heading error (deg)",
               title=f"{cases[0]['layout'].replace('_', ' ')} | {park}")
        ax.grid(axis="both", alpha=.22)
    for ax in list(axes.flat)[len(park_ids):]:
        ax.set_visible(False)
    handles = [Line2D([], [], color=color, linestyle=line, linewidth=1.8)
               for color, line in zip(COLORS, STYLES, strict=True)]
    fig.legend(handles, LABELS, loc="lower center", ncol=3, frameon=False)
    fig.savefig(target, dpi=190)
    plt.close(fig)


def report(verification, output):
    signed = fingerprints([verification, Path(__file__)])
    study = read(verification)
    if study["schema"] != SCHEMA:
        raise ValueError("Use the original qualified holdout runtime records")
    signed.update(study["inputs"])
    require_hashes(signed)
    rows = [inspect(row, signed) for row in study["rows"]]
    require_hashes(signed)
    output.mkdir(parents=True, exist_ok=False)
    save(output / "stop_dynamics.json", dict(inputs=signed, rows=rows, pending=len(study["pending"]),
        scope="All shown traces have zero authorized drive, before locking the chassis or commanding a harvest. "
              "Motor torque caps are settings, not sampled tractive force. Nonzero wheel speed and body yaw "
              "are observations, not proof of their mechanical cause. No tuning on these holdout outcomes."))
    render(rows, output / "holdout_heading_after_brake.png")
    print(json.dumps([{k: r[k] for k in ("id", "ingress", "arm_parking", "error")} for r in rows]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("verification", "output"):
        p.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=True)
    a = p.parse_args()
    report(a.verification, a.output)
