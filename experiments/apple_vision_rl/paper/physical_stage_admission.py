"""Admit only the witnessed stages of an incomplete physical pick, never a successful task."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ..continuous_chunk import EXECUTE_STEPS, HORIZON, PERIOD_NS
from ..continuous_dataset import read_windows
from . import full_orchard_retimed_header_capture as source_headers
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "actual-orchard-incomplete-pick-stage-supervision-v1"
NS = 1_000_000_000


def inspect(folder, inventory):
    plan = read(folder/"physical_trial_plan.json")
    clock = read(folder/"arm_clock_grip_probe.json")
    require_hashes(plan["inputs"] | clock["inputs"])
    site = plan["site"]
    if not clock["confirmed_hold"] or clock["physical_pick"] or (folder/"physical_carry_verified.json").exists():
        raise ValueError("Use a witnessed but incomplete physical attempt for this supervised subset")
    source_headers.verify_source_holds(folder, [site])
    events = read(folder/"harvest.json")["events"]

    def event(key, mandatory=True):
        matches = [e for e in events if e["event"] == key]
        if not matches and not mandatory:
            return None
        if len(matches) != 1:
            raise ValueError(f"Expected one {key} event for the incomplete proof")
        return matches[0]

    hold = event("continuous_bilateral_dwell")
    initial_motion = next(r for r in events if r["event"] == "continuous_teacher_rate_check")["sim_time"]
    grip_time = event("stem_contacts_confirmed")["sim_time"]
    raw_path = folder/"stem_trace.jsonl"
    raw = [r for r in map(json.loads, raw_path.read_text().splitlines()) if r.get("fruit") == hold["model"]]
    grip, = [r for r in raw if r["event"] == "established_grip"]
    if hold["confirmed_samples"] < 40 or hold["duration_s"] < 2.05 or grip_time > grip["sim_s"] + .25:
        raise ValueError("Insufficient source-stamped bilateral holding")
    broken = [r for r in raw if r["event"] == "break"]
    if len(broken) > 1:
        raise ValueError("Ambiguous multiple physical detachment events")
    if broken:
        brk, = broken
        twists = [r for r in events if r["event"] in ("expert_stem_twist_checked", "continuous_grip_twist_checked")]
        if len(twists) != 1:
            raise ValueError("Require one collision-checked physical twist")
        twist = twists[0]
        if twist["event"] == "continuous_grip_twist_checked" and (
                abs(twist["angle_rad"]) != .30 or twist.get("checked_states", 0) < 2 or
                twist.get("cartesian_peak_m", float("inf")) > .003 or
                twist.get("angular_peak_rad", float("inf")) > .035):
            raise ValueError("The sampled native twist did not stay inside the checked motion corridor")
        retreat = event("retreat_selected")["sim_time"]
        end = event("orbit_carry_refused")["sim_time"]
        if (not (brk["left"] and brk["right"] and hold["sim_time"] <= twist["sim_time"] < brk["sim_s"] < retreat < end)
                or any(r["event"] in ("opened_grip", "grip_slipped") and r["sim_s"] < end for r in raw)):
            raise ValueError("Retreat must preserve the same held fruit after valid physical detachment")
    tape = folder/"continuous"/site
    meta_file = tape/"recording.json"
    meta = read(meta_file)
    if meta["site"] != site or Path(meta["source"]) != folder:
        raise ValueError("Causal sensor tape must come from the same original attempt")
    windows, stats = read_windows(tape, HORIZON)
    chosen, traces = {}, set()
    for w in windows:
        t, finish = w.stamp_ns/NS, (w.stamp_ns+HORIZON*PERIOD_NS)/NS
        a = w.actions[:EXECUTE_STEPS]
        movement = np.linalg.norm(a[:, :3].sum(axis=0))
        angle = np.linalg.norm(a[:, 3:6].sum(axis=0))
        gap_change = w.measured[7]-a[:, 6].min()
        stage = None
        if initial_motion-.25 <= t < grip_time and finish <= hold["sim_time"]:
            stage = "close" if gap_change > .001 else "approach" if movement > .003 else None
        if grip_time <= t and finish <= hold["sim_time"] and a[:,6].max()-w.measured[7] < .001:
            stage = "hold"
        if broken and twist["sim_time"]-.40 <= t < brk["sim_s"]+.15 and angle > .006 and finish < end:
            stage = "twist"
        if broken and retreat <= t and finish < end and movement > .003:
            stage = "retreat"
        if stage is not None:
            chosen.setdefault(stage, []).append(w.stamp_ns)
            traces.update(w.tracks)
    if any(len(chosen.get(key, ())) < 4 for key in ("approach", "close")) or (broken and not chosen.get("twist")):
        raise ValueError("No chronologically complete windows for the witnessed stages")
    evidence = fingerprints([folder/"physical_trial_plan.json", folder/"arm_clock_grip_probe.json", raw_path,
                             folder/"harvest.json", meta_file, tape/"samples.jsonl", *traces])
    return dict(site=site, tree=inventory[site], tape=str(tape), windows=chosen, stats=stats,
                native_twist_rad=twist["angle_rad"] if broken else None, successful_pick=False,
                complete_route=False, labels={k:len(v) for k,v in chosen.items()}), evidence | plan["inputs"] | clock["inputs"]


def run(inventory_path, attempts, out):
    listing = read(inventory_path)
    original = {r["site"]:r["tree"] for r in listing["rows"]}
    pins = fingerprints([inventory_path, Path(__file__), Path(source_headers.__file__)]) | listing["inputs"]
    entries, totals = [], Counter()
    for folder in attempts:
        row, sources = inspect(folder, original)
        if row["tree"] == 114:
            raise ValueError("Leave the original predeclared independent test tree untouched")
        pins |= sources
        entries.append(row)
        totals.update(row["labels"])
    require_hashes(pins)
    save(out, dict(schema=SCHEMA, cases=entries, labels=dict(totals), inputs=pins,
        scope="Verified stages only; exclude refusal, loss, opened-on-shutdown, carry and tray labels."))
    print(json.dumps(dict(cases=[{k:v for k,v in r.items() if k not in ("stats", "windows")} for r in entries], labels=totals)),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda raw: Path(raw).resolve()
    p.add_argument("--inventory", type=path, required=True)
    p.add_argument("--attempt", type=path, action="append", required=True)
    p.add_argument("--output", type=path, required=True)
    a = p.parse_args()
    run(a.inventory, a.attempt, a.output)
