"""Independently verify exposure, motion repair, and endpoint evidence."""

import argparse
from collections import deque
import json
import math
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_deadline_evidence import trace_summary
from .orchard_measured_repair import MAX_REFINEMENT_M, eligible_frame
from .orchard_native_direction_pair import WRIST_MODE
from .stem_transport_centered import TOLERANCE_M


def check_captures(path, events, inputs):
    if not path.is_file():
        return dict(selected_frames=0,independently_verified=0)
    inputs.update(fingerprints([path]))
    history = {}
    selected = set()
    with path.open() as stream:
        for line in stream:
            item = json.loads(line)
            slot = history.setdefault((item["step"],item["suffix"]),deque(maxlen=160))
            if item["kind"]=="joint":
                slot.append((item["stamp_ns"],item["jaws_m"]))
                continue
            stamp = item["depth_stamp_ns"]
            receipt = eligible_frame(slot,stamp,item["measured_jaws_m"])
            if receipt!=(item["joint_stamp_ns"],item["joint_jaws_m"]) or max(x[0] for x in slot)!=item["ready_through_ns"]:
                raise ValueError("An accepted exposure lacks the independent, bracketed joint evidence")
            selected.add(stamp)
    joined = [x for x in events if x["event"]=="native_optical_joint_sync" and x["accepted"]]
    for receipt in joined:
        if receipt["depth_stamp_ns"] not in selected:
            raise ValueError("An independently joined frame bypassed the acquisition evidence")
        f = Path(receipt["frame"])
        require_hashes({str(f):receipt["sha256"]})
        inputs[str(f)] = receipt["sha256"]
        with np.load(f,allow_pickle=False) as p:
            if int(p["depth_stamp_ns"])!=receipt["depth_stamp_ns"]:
                raise ValueError("The depth timestamp is not the one in the stored data")
    joints = path.with_name("optical_joint_samples.jsonl")
    if joints.is_file():
        inputs.update(fingerprints([joints]))
    return dict(selected_frames=len(selected),independently_verified=len(joined))


def check_repair(path, row, inputs):
    h = path/"harvest.json"
    mobile = row["mobile"]
    if not h.is_file():
        return dict(full_task=False,error=mobile.get("error"))
    events = read(h)["events"]
    inputs.update(fingerprints([h]))
    captures = check_captures(path/"whole_task/frame_acceptance.jsonl",events,inputs)
    advance = unique(events,"orchard_measured_advance")
    correction = unique(events,"orchard_measured_residual")
    if advance and advance["used_replan"]:
        rechecked = unique(events,"orchard_contact_budget",phase="rebased_advance")
        if not rechecked or not rechecked["admitted"] or not advance["begin_ns"]<=rechecked["checked_ns"]<advance["end_ns"]:
            raise ValueError("A rebased move must be collision-checked and re-budgeted before execution")
    if correction:
        if not TOLERANCE_M<abs(correction["requested_m"])<=MAX_REFINEMENT_M:
            raise ValueError("Correction falls outside its optional bounded envelope")
        proof,first = (unique(events,ev) for ev in ("paper_bilateral_clearance_verified","paper_stem_mobile_axis"))
        budget = unique(events,"orchard_contact_budget",phase="residual_refinement")
        if not budget or not budget["admitted"] or not first["accepted"] or proof["passed"]!=correction["passed"]:
            raise ValueError("Optional correction was not ordered after a verified first measurement")
        for key,checksum in (("previous_frame","previous_sha256"),("frame","sha256")):
            if key in correction:
                require_hashes({correction[key]:correction[checksum]})
                inputs[correction[key]] = correction[checksum]
        if correction["passed"]:
            new = correction["current"]
            t = correction["stamp_ns"]
            paired = unique(events,"native_optical_joint_sync",depth_stamp_ns=t,accepted=True)
            if not paired or paired["frame"]!=correction["frame"] or not new["valid"] or abs(new["offset_m"])>TOLERANCE_M:
                raise ValueError("Optional correction passed without a real post-motion observation")
    result = trace_summary(path,inputs,dict(motion=mobile,view=row["view"],outcome=row["outcome"]))
    result.update(captures=captures,measured_advance=advance,residual=correction)
    if result.get("stages") and any(not math.isfinite(s["available_s"]) for s in result["stages"]):
        raise ValueError("Nonfinite deadline evidence")
    return result


def audit(root, starting, verified, output):
    manifest, origin, final = read(root/"comparison.json"),read(starting),read(verified)
    require_hashes(manifest["inputs"]|origin["inputs"]|final["inputs"])
    old = {(r["tree"],r["method"]):r for r in origin["runs"]}
    inputs = fingerprints([Path(__file__),root/"comparison.json",starting,verified])
    rows = []
    for row in final["runs"]:
        if row["status"]!="tested":
            raise ValueError("Do not turn a missing follow-up into a completed comparison")
        tree,method = row["tree"],row["method"]
        slug = f"tree_{tree:03d}"
        path = root/slug/method/"runs"/f"{slug}_{WRIST_MODE}"
        proof = check_repair(path,row,inputs)
        ref = old[(tree,method)]
        rows.append(dict(tree=tree,method=method,prior_error=ref["mobile"].get("error"),
                         prior_full_task=ref["mobile"]["full_task"],view_choice=(row["decision"] or {}).get("choice"),**proof))
    save(output,dict(inputs=inputs,rows=rows,scope="Post-diagnostic same-tree repeats, not independent generalization data."))
    print(json.dumps([{k:r[k] for k in ("tree","method","full_task","error")} for r in rows]),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root","starting","verified","output"):
        p.add_argument("--"+name,type=Path,required=True)
    a = p.parse_args()
    audit(a.root,a.starting,a.verified,a.output)


if __name__=="__main__":
    main()
