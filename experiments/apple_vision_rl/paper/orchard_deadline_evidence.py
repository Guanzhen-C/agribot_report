"""Audit same-tree timing treatments against raw image and feedback clocks."""

import argparse
import json
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_deadline_harvest import MAX_AGE_NS, contact_budget
from .orchard_native_direction_pair import WRIST_MODE, audit as audit_native
from .orchard_rolling_settle import StillWindow


def rolling_feedback(path):
    window = StillWindow()
    count = 0
    source_stamp = None
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if "sample" in row:
                window.update(row["sample"])
                source_stamp = row["sample"]["stamp"]
            else:
                if (source_stamp is None or (row["first_ns"],row["latest_ns"]) != (window.first,window.latest) or
                        not window.covers(row["accepted_ns"],source_stamp)):
                    raise ValueError("A rolling stop receipt is not backed by consecutive measured telemetry")
                count += 1
    return count


def trace_summary(path, inputs, physical):
    trace = path/"harvest.json"
    if not trace.is_file():
        return dict(outcome=physical["outcome"],full_task=False)
    inputs.update(fingerprints([trace]))
    events = read(trace)["events"]
    recorded = unique(events,"paper_stem_temporal_anchors")
    syncs = [x for x in events if x["event"]=="native_optical_joint_sync" and x["accepted"]]
    receipts = {x["frame"]:x for x in syncs}
    first = unique(events,"paper_stem_pre_vla_observation")
    optic = unique(events,"paper_stem_mobile_axis")
    vote = unique(events,"task_policy_step",guard_state="at_stem")
    after = unique(events,"paper_stem_post_vla_recheck")
    switched = unique(events,"advance_direction_executed")
    plan = unique(events,"orchard_contact_plan_ready")
    delay = unique(events,"orchard_isolated_delay")
    second = unique(events,"orchard_second_view_budget")
    settled = path/"rolling_park_feedback.jsonl"
    exists = settled.is_file()
    if exists:
        inputs.update(fingerprints([settled]))
    summary = dict(outcome=physical["outcome"],full_task=physical["motion"]["full_task"],
                   error=physical["motion"].get("error"),rolling_receipts=rolling_feedback(settled) if exists else 0,
                   deposited=physical["view"]["deposited"],contact_pads=physical["motion"].get("bilateral"),
                   delay=delay,second_view_budget=second)

    def receipt(row):
        file = Path(row["frame"])
        require_hashes({str(file):row["sha256"]})
        inputs[str(file)] = row["sha256"]
        with np.load(file,allow_pickle=False) as data:
            stamp = int(data["depth_stamp_ns"])
            if stamp!=row["depth_stamp_ns"]:
                raise ValueError("Synchronized frame timestamp differs from raw depth")
        return stamp

    if delay:
        req = round(delay["requested_s"]*1e9)
        if delay["finish_ns"]-delay["start_ns"]<req or delay["anchor_ns"]>=delay["start_ns"]:
            raise ValueError("The injected retrace did not produce the claimed delay")
        early, = [r for r in syncs if r["depth_stamp_ns"]==delay["anchor_ns"]]
        receipt(early)
        if not second or second["first_anchor_ns"]!=delay["anchor_ns"]:
            raise ValueError("A delayed branch must report the following decision")
    if second and not second["admitted"] and (recorded or switched or vote):
        raise ValueError("A veto at the first landmark must not authorize any approach or closure")
    gates = [x for x in events if x["event"]=="orchard_contact_budget"]
    summary["stages"] = gates
    if not recorded:
        if gates or switched or summary["full_task"]:
            raise ValueError("Contact work ran without the recorded two-camera evidence")
        return summary

    anchors = recorded["anchors"]
    if len(anchors)!=2:
        raise ValueError("Expected exactly two independently verified landmark frames")
    stamps = []
    for anchor in anchors:
        verified = receipt(receipts[anchor["path"]])
        if (anchor["stamp"],anchor["sha256"]) != (verified,inputs[anchor["path"]]):
            raise ValueError("Stem landmark metadata do not match the raw image")
        stamps.append(verified)
    if not plan or round(plan["sim_time"]*1e9)>stamps[0]:
        raise ValueError("The trajectory certificate did not precede actual acquisition")
    for decision in gates:
        recalculated = contact_budget(stamps,decision["checked_ns"],decision["remaining_work_s"])
        if any(decision[k]!=v for k,v in recalculated.items()):
            raise ValueError("Reported execution budget differs from the measured clocks")
    if any(not x["admitted"] for x in gates[:-1]):
        raise ValueError("A rejected stage must end this run")
    if gates and not gates[-1]["admitted"] and (vote or after or summary["full_task"]):
        raise ValueError("A vetoed pre-terminal stage must not progress to CLOSE")

    history = {}
    if first:
        current, = [r for r in syncs if r["depth_stamp_ns"]==first["stamp_ns"]]
        history["first_terminal"] = receipt(current)
    if optic and "after_frame" in optic:
        history["post_correction"] = receipt(receipts[optic["after_frame"]])
    if vote:
        current, = [r for r in syncs if r["depth_stamp_ns"]==vote["wrist_stamp_ns"]]
        history["final_vla_image"] = receipt(current)
    summary.update(anchor_stamps_ns=stamps,independent_spacing_mm=recorded["advance_m"]*1000.,
                   ages_s={k:[(v-s)*1e-9 for s in stamps] for k,v in history.items()},
                   inliers=None if not optic else (optic["before"].get("fragment") or {}).get("inliers"),
                   post_offset_mm=None if not optic or not optic.get("after",{}).get("valid")
                   else optic["after"]["offset_m"]*1000.)
    if after and after["passed"]:
        stamp = history["final_vla_image"]
        if not all(0<stamp-s<=MAX_AGE_NS for s in stamps):
            raise ValueError("Passed final check after a real frame expired")
    if summary["full_task"] and (not after or not after["passed"] or not gates or not all(x["admitted"] for x in gates)):
        raise ValueError("Missing the original post-VLA test or an admitted temporal schedule")
    return summary


def audit(root):
    cases = [("independent_phase_wait",root),("rolling_feedback",root/"feedback"/"observed"),
             ("rolling_with_delay",root/"feedback"/"delayed"),
             ("source_clock_feedback",root/"clock_verified"/"observed"),
             ("source_clock_with_delay",root/"clock_verified"/"delayed")]
    results = []
    inputs = fingerprints([Path(__file__)])
    for condition,folder in cases:
        native = folder/"native_audit.json"
        if not native.exists():
            audit_native(folder,native)
        result = read(native)
        require_hashes(result["inputs"])
        inputs.update(result["inputs"])
        inputs.update(fingerprints([native]))
        row, = result["results"]
        native_dir = folder/f"tree_{row['tree']:03d}"/"learned"/"runs"/f"tree_{row['tree']:03d}_{WRIST_MODE}"
        results.append(dict(condition=condition,**trace_summary(native_dir,inputs,row)))
    report = root/"timing_audit.json"
    save(report,dict(inputs=inputs,rows=results,
         scope="Postdiagnostic timing protocol on the same orchard tree. Native success and deliberate "
               "timing injection are separate outcomes, not independent trees."))
    print(json.dumps([dict(condition=r["condition"],full_task=r["full_task"],outcome=r["outcome"],
                           ages_s=r.get("ages_s"),rolling_receipts=r.get("rolling_receipts")) for r in results]),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=lambda s:Path(s).resolve(),required=True)
    audit(p.parse_args().root)


if __name__=="__main__":
    main()
