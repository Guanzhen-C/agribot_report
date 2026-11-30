"""Verify which physical mobile outcomes actually exercised phase recovery."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_phase_gate import VOTE_MARGIN, trigger
from .orchard_phase_mobile_challenge import CLOSER_M, ROLES, STUDY
from .orchard_phase_native_evidence import collect
from .orchard_pregrasp_scores import native_output
from .stem_match_plan import pose_gap


def verify_view(entry,events,signed):
    axis = np.asarray(entry["axis"],dtype=float)
    start,goal,actual = (np.asarray(entry[k],dtype=float) for k in ("initial","target","measured"))
    norm = float(np.linalg.norm(axis))
    moved = actual[:3]-start[:3]
    if (entry["request_m"] != CLOSER_M or abs(norm-1.)>1e-6 or entry["begin_ns"]>=entry["present_ns"] or
            not np.allclose(goal[:3]-start[:3],CLOSER_M*axis,rtol=0.,atol=1e-8) or
            np.linalg.norm(moved-CLOSER_M*axis)>.0015 or pose_gap(actual,start)[1]>.012):
        raise ValueError("Physical view perturbation does not reproduce at the original checked arm")
    # Match the first usable image after the movement, not the possibly masked legacy vote.
    frames = [s for s in events if s["event"] == "native_optical_joint_sync" and
              s["step"] == entry["step"] and s["accepted"] and s["depth_stamp_ns"]>entry["present_ns"]]
    if not frames:
        return dict(actual_shift_mm=float(moved@axis)*1000,path=None)
    proof = min(frames,key=lambda f:f["depth_stamp_ns"])
    path = Path(proof["frame"])
    require_hashes({str(path):proof["sha256"]})
    signed[str(path)] = proof["sha256"]
    with np.load(path,allow_pickle=False) as f:
        body = pose_gap(f["base_in_world"],entry["base"])
        hand = pose_gap(f["tcp_in_base"],actual)
        stamp = int(f["depth_stamp_ns"])
        if (stamp != proof["depth_stamp_ns"] or hand[0]>.0015 or hand[1]>.012 or
                body[0]>.004 or body[1]>.015):
            raise ValueError("The first fresh synchronized frame was not from the moved arm and locked park")
    return dict(actual_shift_mm=float(moved@axis)*1000,path=str(path),first_ns=stamp)


def initial_vote(events, step, stamp):
    gate = unique(events,"phase_gate_trigger",step=step)
    choices = [e for e in events if e["event"]=="pregrasp_reobservation" and e["step"]==step]
    first = (gate or next(iter(choices),None) or
             unique(events,"task_policy_step",step=step,guard_state="pregrasp"))
    if not first:
        return None
    time = first["stamps"][0] if "stamps" in first else first.get("wrist_ns",first.get("wrist_stamp_ns"))
    if time != stamp:
        raise ValueError("Original pregrasp vote does not use the first registered perturbed view")
    return native_output(first["scores"],VOTE_MARGIN)


def audit(root,out):
    source = root/"protocol.json"
    p=read(source)
    require_hashes(p["inputs"])
    if p["study"]!=STUDY or p["closer_m"]!=CLOSER_M:
        raise ValueError("The native runs must use the registered real view stress")
    if not (out/"verified.json").is_file():
        collect(root,out)
    video = out/"verified.json"
    d = read(video)
    require_hashes(d["inputs"])
    signed = d["inputs"] | fingerprints([source,video,Path(__file__)])
    rows = []
    for r in d["rows"]:
        if not r.get("run") or not (Path(r["run"])/"harvest.json").is_file():
            rows.append(r|dict(physical_view=None,initial_vote=None,triggered_full=False))
            continue
        h = Path(r["run"])/"harvest.json"
        events = read(h)["events"]
        signed |= fingerprints([h])
        stamp = unique(events,"phase_challenge_position")
        if stamp:
            motion = verify_view(stamp,events,signed)
            first = initial_vote(events,stamp["step"],motion["first_ns"]) if motion["path"] else None
        else:
            motion,first = None,None
        full = r["stages"]["full_task"]
        if (full or r["retry"]) and (not motion or not first):
            raise ValueError("Outcome allegedly exercised the challenge without a measured camera exposure")
        reason = trigger(first["action"],first["margin"]) if first else None
        recovered = bool(r["retry"] and r["retry"]["resumed"])
        rows.append(r|dict(physical_view=motion,initial_vote=first,phase_reason=reason,triggered_full=bool(full and recovered)))
    counts = {role:Counter() for role in ROLES}
    for r in rows:
        counts[r["role"]].update(dict(issued=1,measured_views=int(bool(r["initial_vote"])),
             eligible=int(bool(r.get("phase_reason"))),full=int(bool(r["stages"].get("full_task"))),
             recovered=int(bool(r["retry"] and r["retry"]["resumed"])),triggered_full=int(r["triggered_full"])))
    save(out/"controlled_verified.json",dict(inputs=signed,rows=rows,counts=counts,scope=p["scope"]))
    print(json.dumps(counts),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","output"):
        parser.add_argument("--"+key,required=True,type=lambda s:Path(s).resolve())
    a=parser.parse_args()
    audit(a.root,a.output)
