"""Recover physically verified prefixes from finished, incomplete original-orchard trials."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ..continuous_chunk import EXECUTE_STEPS, HORIZON, PERIOD_NS
from ..continuous_dataset import read_windows
from .approach_capture import fingerprints, require_hashes
from .full_orchard_retimed_header_capture import verify_source_holds
from .joint_stations import read, save
from .physical_stage_admission import NS, SCHEMA, inspect


def by_event(rows, *names):
    selected = [r for r in rows if r["event"] in names]
    if len(selected) != 1:
        raise ValueError(f"Expected exactly one observed event among {names}")
    return selected[0]


def inspected_prefix(folder, inventory):
    """Certify nothing from retreat onward when the carry planner never published a refusal event."""
    plan_file, clock_file = folder/"physical_trial_plan.json", folder/"arm_clock_grip_probe.json"
    plan, clock = read(plan_file), read(clock_file)
    pins = plan["inputs"] | clock["inputs"]
    require_hashes(pins)
    site = plan["site"]
    if not clock["confirmed_hold"] or clock["physical_pick"] or (folder/"physical_carry_verified.json").exists():
        raise ValueError("A staged prefix requires verified pre-transfer contact and no complete capture")
    verify_source_holds(folder, [site])
    harvest, raw_path = folder/"harvest.json", folder/"stem_trace.jsonl"
    events = read(harvest)["events"]
    first = next(e["sim_time"] for e in events if e["event"] == "continuous_teacher_rate_check")
    dwell = by_event(events, "continuous_bilateral_dwell")
    pinch = by_event(events, "stem_contacts_confirmed")
    trace = [o for o in map(json.loads, raw_path.read_text().splitlines()) if o.get("fruit") == dwell["model"]]
    grip = by_event(trace, "established_grip")
    twist = by_event(events, "expert_stem_twist_checked", "continuous_grip_twist_checked")
    detach = by_event(trace, "break")
    retreat = by_event(events, "retreat_selected")["sim_time"]
    if (pinch.get("model") != dwell["model"] or not detach["left"] or not detach["right"] or abs(twist["angle_rad"]) != .30
            or dwell["confirmed_samples"] < 40 or dwell["duration_s"] < 2.05
            or not first <= pinch["sim_time"] <= grip["sim_s"]+.25 < dwell["sim_time"] <= twist["sim_time"] < detach["sim_s"] < retreat
            or any(o["event"] in ("opened_grip", "grip_slipped") and o["sim_s"] < retreat for o in trace)):
        raise ValueError("Missing continuously held pre-transfer stem evidence")
    if twist["event"] == "continuous_grip_twist_checked" and (twist.get("checked_states", 0) < 2 or
            twist.get("cartesian_peak_m", 1.) > .003 or twist.get("angular_peak_rad", 1.) > .035):
        raise ValueError("Reject an uncertified trajectory outside the native twist envelope")
    tape = folder/"continuous"/site
    meta_file = tape/"recording.json"
    meta = read(meta_file)
    if meta["site"] != site or Path(meta["source"]) != folder:
        raise ValueError("The recorded observation stream must belong to this original fruit trial")
    windows, stats = read_windows(tape, HORIZON)
    chosen, images = {}, set()
    for w in windows:
        t, end = w.stamp_ns/NS, (w.stamp_ns+HORIZON*PERIOD_NS)/NS
        a = w.actions[:EXECUTE_STEPS]
        stage = None
        if first-.25 <= t < pinch["sim_time"] and end <= dwell["sim_time"]:
            if w.measured[7] - a[:,6].min() > .001:
                stage = "close"
            elif np.linalg.norm(a[:,:3].sum(axis=0)) > .003:
                stage = "approach"
        elif pinch["sim_time"] <= t and end <= dwell["sim_time"] and a[:,6].max()-w.measured[7] < .001:
            stage = "hold"
        elif twist["sim_time"]-.40 <= t < detach["sim_s"]+.15 and end < retreat and np.linalg.norm(a[:,3:6].sum(axis=0)) > .006:
            stage = "twist"
        if stage:
            chosen.setdefault(stage, []).append(w.stamp_ns)
            images.update(w.tracks)
    if any(len(chosen.get(key, ())) < 4 for key in ("approach", "close")) or not chosen.get("twist"):
        raise ValueError("No complete causal RGB/action windows at the qualified events")
    evidence = fingerprints([plan_file, clock_file, harvest, raw_path, meta_file, tape/"samples.jsonl", *images])
    return dict(site=site, tree=inventory[site], tape=str(tape), windows=chosen, stats=stats, cutoff_s=retreat,
                successful_pick=False, complete_route=False, labels={k:len(v) for k,v in chosen.items()}), pins | evidence


def probe(folder, trees):
    try:
        return inspect(folder, trees)
    except ValueError as error:
        if str(error) != "Expected one orbit_carry_refused event for the incomplete proof":
            raise
    return inspected_prefix(folder, trees)


def run(args):
    trees = {r["site"]:r["tree"] for r in read(args.inventory)["rows"]}
    held = {47, 114, 195}
    choices = {p: None for p in args.attempt}
    for wave in args.wave:
        for record in (wave/"results").glob("*.json"):
            info = read(record)
            if not info.get("verified"):
                case = info["case"]
                trial = wave/"trials"/case["key"]
                marker = trial/"arm_clock_grip_probe.json"
                if trees[case["site"]] not in held and marker.is_file() and read(marker).get("confirmed_hold") is True:
                    choices[trial] = record
    pins = fingerprints([args.inventory, Path(__file__), Path(inspect.__code__.co_filename)])
    accepted, rejected, totals = [], [], Counter()
    for trial, record in sorted(choices.items()):
        try:
            case, source = probe(trial, trees)
            if case["tree"] in held:
                raise ValueError("The independent holdout cannot supervise the trained policy")
        except (ValueError, OSError, KeyError, StopIteration) as error:
            rejected.append(dict(source=str(trial), reason=str(error)))
            continue
        accepted.append(case)
        totals.update(case["labels"])
        pins |= source | (fingerprints([record]) if record else {})
    if not accepted:
        raise RuntimeError("No archived incomplete attempt had certified physical stages")
    require_hashes(pins)
    save(args.output, dict(schema=SCHEMA, cases=accepted, labels=dict(totals), rejected=rejected, inputs=pins,
        scope="Only chronologically witnessed arm commands before failure. No completed pickup, carry, release or deposit labels."))
    print(json.dumps(dict(cases=len(accepted), trees=len({r["tree"] for r in accepted}), labels=dict(totals), rejected=rejected)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda value:Path(value).resolve()
    p.add_argument("--inventory", type=path, required=True)
    p.add_argument("--output", type=path, required=True)
    for name in ("attempt", "wave"):
        p.add_argument("--"+name, type=path, action="append", default=[])
    run(p.parse_args())
