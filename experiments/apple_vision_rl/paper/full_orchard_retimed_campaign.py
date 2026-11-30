"""Replay a sealed set of original stops and independently admit the new slow demonstration files."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_dataset import audit_recording, read_windows
from .approach_capture import fingerprints, require_hashes
from .full_orchard_batch_receipt import verify
from .full_orchard_campaign import isolated_command
from .full_orchard_collect import load_plan
from .full_orchard_dataset import build
from .full_orchard_empty_tray_batch import POLICY, batch_sites
from .full_orchard_guarded_frontier import inspect_receipt
from .full_orchard_retimed_capture import (
    HOLD_CONTACT_AGE_S, HOLD_DRIFT_M, HOLD_DRIFT_RAD, HOLD_MAX_GAP_S, HOLD_S, MAX_JAW_GAP_M, is_stem_pad_pair,
)
from .joint_stations import read, save


def seal_empty_tray_frontier(original, output):
    approved = read(original)
    pins = approved["inputs"] | fingerprints([Path(__file__), original])
    require_hashes(pins)
    output.mkdir(parents=True, exist_ok=False)
    final = []
    for i, row in enumerate(approved["passes"], 1):
        plan = Path(row["plan"])
        spec, sites = load_plan(plan, allow_unloading=True)
        if row["inputs"] != fingerprints([plan]) or row["sites"] != sites:
            raise ValueError("The replay does not match the original route precheck")
        packed = spec | dict(empty_tray_policy=POLICY, inputs=spec["inputs"] | row["inputs"] | pins)
        if batch_sites(packed) != sites:
            raise ValueError("Do not alter the certified order of the original stops")
        path = output/f"capture_pass_{i:02d}.json"
        save(path, packed)
        final.append(dict(plan=str(path), sites=sites, inputs=fingerprints([path])))
    target = output/"replay_frontier.json"
    save(target, approved | dict(passes=final, inputs=pins))
    return target


def check_dwell(entry):
    rows, model = entry["rows"], entry["model"]
    for row in rows:
        if not all(math.isfinite(row[key]) for key in ("sim_s", "joint_receipt", "measured_gap_m")):
            raise ValueError("The closed-gripper feedback contains a nonfinite sample")
    if len(rows) < 6 or rows[-1]["sim_s"]-rows[0]["sim_s"] < HOLD_S:
        raise ValueError("Duration of the observed two-finger hold was too short")
    if any(not (0. < b["sim_s"]-a["sim_s"] <= HOLD_MAX_GAP_S and b["joint_receipt"] > a["joint_receipt"])
           for a, b in zip(rows, rows[1:])):
        raise ValueError("Nonfresh wrist feedback in the closed gripper hold")
    if any(row["contact_interruptions"] != rows[0]["contact_interruptions"] for row in rows):
        raise ValueError("A finger sensor reported an interruption during the stable hold")
    positions = np.asarray([row["measured_tcp_m"] for row in rows], dtype=float)
    quaternions = np.asarray([row["measured_tcp_xyzw"] for row in rows], dtype=float)
    if (positions.shape != (len(rows), 3) or quaternions.shape != (len(rows), 4) or
            not np.isfinite(positions).all() or not np.isfinite(quaternions).all() or
            not np.allclose(np.linalg.norm(quaternions, axis=1), 1., atol=1.e-5, rtol=0.)):
        raise ValueError("Invalid raw positions or unit quaternions during closure")
    relative = Rotation.from_quat(quaternions) * Rotation.from_quat(quaternions[0]).inv()
    if (np.linalg.norm(positions-positions[0], axis=1).max() > HOLD_DRIFT_M or
            relative.magnitude().max() > HOLD_DRIFT_RAD):
        raise ValueError("The measured wrist poses exceeded the permitted dwell drift")
    for row in rows:
        if not 0. <= row["measured_gap_m"] <= MAX_JAW_GAP_M or len(row["pad_pairs"]) != 2:
            raise ValueError("An unstable closing pose was recorded as a qualified hold")
        for side, (stamp, pair) in enumerate(row["pad_pairs"], 1):
            if (not 0. <= row["sim_s"]-stamp <= HOLD_CONTACT_AGE_S or not is_stem_pad_pair(model, side, pair)):
                raise ValueError("The contact was stale or did not name the same original stem and expected finger")


def dense_witness(capture, proof):
    terminal = read(capture / "verified_collection.json")
    require_hashes(terminal["inputs"])
    episodes = {}
    if not terminal["captures"]:
        return episodes
    path = Path(terminal["continuous_teacher_witness"])
    holds = [json.loads(line) for line in path.read_text().splitlines()]
    dwell = {row["site"]: row for row in holds}
    if len(dwell) != len(holds):
        raise ValueError("Duplicate closure witnesses for a single original fruit")
    for item in terminal["captures"]:
        site = item["site"]
        if dwell[site]["model"] != item["model"]:
            raise ValueError("The closure witness does not refer to the deposited fruit")
        check_dwell(dwell[site])
        folder = capture/"continuous"/site
        audit_recording(folder, proof)
        windows, stats = read_windows(folder, 16)
        harvest = read(capture/"episodes"/site/"harvest.json")
        phases = {row["action"]: float(row["sim_time"]) for row in harvest["events"] if row["event"] == "task_policy_step"}
        known = sum(phases["ADVANCE"] <= sample.stamp_ns/1.e9 < phases["DETACH"] for sample in windows)
        prefix_near = sum(phases["ADVANCE"] <= sample.stamp_ns/1.e9 and
                          sample.stamp_ns/1.e9+.4 <= phases["DETACH"] for sample in windows)
        episodes[site] = dict(folder=str(folder), usable=stats["usable"], close_anchor_count=known,
                              contact_prefix_count=prefix_near, dwell_samples=len(dwell[site]["rows"]),
                              evidence=fingerprints([path, folder/"recording.json", folder/"samples.jsonl"]))
    return episodes


def run(args):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("99", "1"):
        raise RuntimeError("Use the serial software-only research controller")
    snapshot = args.snapshot
    prior, _, _, entries = inspect_receipt(snapshot)
    seen, completed = set(), {p[0] for p in entries.values()}
    runs = [Path(p) for p in prior["runs"]]
    approved, output = read(args.frontier), args.output
    pins = approved["inputs"] | prior["inputs"] | fingerprints(
        [Path(__file__), args.snapshot, args.frontier, args.coverage, args.fixed, args.wood, args.fixed_plugin, args.brake_plugin])
    plans = []
    for row in approved["passes"]:
        plan = Path(row["plan"])
        mission, sites = load_plan(plan, allow_unloading=True)
        if (row["inputs"] != fingerprints([plan]) or row["sites"] != sites or batch_sites(mission) != sites or set(sites)-completed
                or seen.intersection(sites)):
            raise ValueError("Replay of only the exact previously admitted original fruit is authorized in this campaign")
        plans.append((plan, sites))
        pins |= mission["inputs"] | row["inputs"]
        seen.update(sites)
    require_hashes(pins)
    output.mkdir(parents=True, exist_ok=False)
    registration = output/"replay_registration.json"
    save(registration, dict(inputs=pins, sites=sorted(seen), scope="Retimed replay; distinct trajectories, not new fruit."))
    rows = []
    for i, (plan, sites) in enumerate(plans, 1):
        slot = output/f"pass_{i:03d}"
        slot.mkdir()
        capture = slot/"capture"
        command = isolated_command("full_orchard_retimed_capture", 94, ["--plan", plan, "--wood", args.wood, "--output",
                          capture, "--fixed-plugin", args.fixed_plugin, "--brake-plugin", args.brake_plugin])
        ledger, proof = slot/"ledger.json", slot/"verified_snapshot.json"
        try:
            build(args.coverage, [*runs, capture], ledger)
            counts = verify(snapshot, ledger, args.fixed, [capture], proof)
        except (ValueError, RuntimeError, OSError) as error:
            rows.append(dict(sites=sites, status="independent_route_audit_failed", message=str(error), exit=command.returncode))
        else:
            state = read(capture/"mission.json")["status"]
            snapshot = proof
            runs.append(capture)
            result = dict(sites=sites, status=state, snapshot=str(snapshot), summary=counts)
            if state == "complete_route":
                try:
                    result["dense"] = dense_witness(capture, proof)
                    result["dense_status"] = "verified"
                except (KeyError, OSError, ValueError, RuntimeError) as error:
                    result.update(dense_status="invalid", dense_message=str(error))
            rows.append(result)
        save(slot/"outcome.json", rows[-1])
        print(json.dumps(rows[-1]), flush=True)
    save(output/"replay_summary.json", dict(latest_verified_snapshot=str(snapshot), captured=rows,
         inputs=pins | fingerprints([registration, snapshot]), scope="No replay counted as a new original fruit."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("frontier", "snapshot", "coverage", "fixed", "wood", "fixed-plugin", "brake-plugin", "output"):
        p.add_argument("--"+key, type=lambda v:Path(v).resolve(), required=True)
    run(p.parse_args())
