"""Audit paired parked-vehicle runs from raw motion, camera and contact feedback."""

import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .fruit_target import BIND_RADIUS_M
from .heldout_results import native_pad_counts, unique
from .joint_stations import read, save
from .live_mechanical_wrist import checked
from .mechanical_view_graph import pose_errors
from .wrist_view_geometry import corroborates


def feedback(path):
    messages, contacts = [0,0],[0,0]
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            i = row["pad"]-1
            if i not in (0,1):
                raise ValueError("Unexpected contact sensor")
            messages[i] += 1
            contacts[i] += len(row["pairs"])
    return messages,contacts


def audit_one(root, tree, mode, archive, sources):
    directory = root/"runs"/f"tree_{tree:03d}_{mode}"
    exit_path = directory.with_suffix(".exit.json")
    if not exit_path.is_file():
        raise ValueError("Do not drop an incomplete or missing paired trial from the denominator")
    process = read(exit_path)
    if (process["tree"],process["mode"])!=(tree,mode):
        raise ValueError("Exit ledger does not belong to this run")
    files = [exit_path,directory.with_suffix(".log")]
    for path in ("mission.json","harvest.json","arm_commands.jsonl","base_contacts.jsonl",
                 "closing_feedback.jsonl","gazebo_harvest.mp4","whole_task/passive_pad_contacts.jsonl",
                 "whole_task/visual_target_frame.npz"):
        local = directory/path
        if local.is_file():
            files.append(local)
    sources.update(fingerprints(files))
    expected = archive["site"]
    out = dict(tree=tree,mode=mode,expected_site=expected,process_exit=process["code"],directory=str(directory))
    if not all((directory/f).is_file() for f in ("mission.json","harvest.json")):
        if process["code"]==0:
            raise ValueError("Successful trial has no native reports")
        return out | dict(status="no_native_mission_report",acquired=False,full_parked_task=False)
    mission,report = [read(directory/f) for f in ("mission.json","harvest.json")]
    if mission["physical_can"] or mission["wrist_trial"]["tree"]!=tree or mission["wrist_trial"]["mode"]!=mode:
        raise ValueError("Result not from the declared software-only pair")
    e = report["events"]
    asked = [r for r in e if r["event"]=="native_checked_wrist_action"]
    frames = [r for r in e if r["event"]=="native_checked_wrist_observation"]
    cue = unique(e,"native_checked_wrist_cue")
    anchor = unique(e,"native_checked_wrist_stowed")
    acquired = unique(e,"native_checked_wrist_identity")
    bound = unique(e,"paper_visual_target_bound")
    observed = {}
    for row in frames:
        path = Path(row["path"])
        if not path.is_relative_to(directory/"whole_task") or row["path"] in observed:
            raise ValueError("Unexpected measured view path or duplicate frame")
        require_hashes({str(path):row["sha256"]})
        sources[str(path)] = row["sha256"]
        with np.load(path,allow_pickle=False) as f:
            if not (np.allclose(f["camera_in_base"],row["camera"]) and int(f["stamp_ns"])==row["stamp_ns"]):
                raise ValueError("Actual image calibration or clock does not match its event")
        observed[row["path"]] = row
    ids = [r["action"] for r in asked]
    for i,row in enumerate(asked):
        if row["history"]!=ids[:i] or row["action"] not in row["legal"] or i>=3 or len(set(ids))!=len(ids):
            raise ValueError("An executed action escaped the registered three-view policy")
    if [r["action"] for r in frames]!=ids[:len(frames)]:
        raise ValueError("Measured view order does not match executed commands")
    stream = directory/"whole_task/passive_pad_contacts.jsonl"
    messages,pairs = feedback(stream) if stream.is_file() else ([0,0],[0,0])
    fault = unique(e,"manipulation_settle_timeout")
    final_motion_stamp = (anchor or unique(e,"failed") or e[-1])["sim_time"] if e else None
    motions = [r for r in e if r["event"]=="motion_execution_completed"
               and cue and cue["sim_time"] < r["sim_time"] <= final_motion_stamp]
    stowed = False
    if anchor:
        if (anchor["history"]!=ids or not cue or anchor["feedback_messages"]!=messages or anchor["pad_contacts"]!=pairs
                or not all(n>0 for n in messages)):
            raise ValueError("Passive-view contact/return evidence incomplete")
        stowed = (len(motions)==len(ids)+1 and not any(pairs) and
                  anchor["maximum_joint_error_rad"]<=.02 and anchor["base_drift_m"]<=.004)
    model = None
    if acquired:
        witness,final = (observed[acquired[k]] for k in ("witness","confirmed"))
        if (not stowed or acquired["site"]!=expected or not bound or bound["site"]!=expected or
                not 0.<=bound["measured_association_error_m"]<=BIND_RADIUS_M or not corroborates(witness,final) or
                not math.isclose(math.dist(witness["camera"][:3],final["camera"][:3]),acquired["baseline_m"],abs_tol=1e-10)):
            raise ValueError("Native confirmation does not bind the registered target with two measured views")
        model = bound["model"]
    actions = [r for r in e if r["event"]=="task_policy_step"]
    bilateral = unique(e,"stem_contacts_confirmed",model=model)
    pads = native_pad_counts(bilateral,model) if bilateral else [0,0]
    detachment = unique(e,"stem_detached_from_tree",model=model)
    deposit = unique(e,"fruit_deposited",model=model)
    finish = unique(e,"vla_task_completed",model=model)
    verified = unique(e,"paper_bilateral_clearance_verified",passed=True)
    full = bool(process["code"]==0 and acquired and verified and all(pads) and detachment and deposit and finish and
                finish["scripted_demonstration"] is False and report["harvested"]==[model] and
                bilateral["sim_time"]<=detachment["sim_time"]<deposit["sim_time"]<=finish["sim_time"])
    if process["code"]==0 and not full:
        raise ValueError("A full parked harvest needs raw bilateral contact, release and final stow evidence")
    return out | dict(status=mission["status"],error=mission.get("error"),view_order=ids,frames=len(frames),
          acquired=bool(acquired),parked_stow=stowed,passive_pad_contacts=pairs,passive_pad_feedback=messages,
          native_motion_count_including_return=len(motions),
          native_motion_sim_sec=sum(r["sim_duration_sec"] for r in motions),
          actual_minus_registered_base_errors_m_rad=pose_errors(cue["base"],archive["base"]) if cue else None,
          settle_timeout=fault,
          actual_camera_parallax_m=acquired["baseline_m"] if acquired else None,
          identity_error_m=bound["measured_association_error_m"] if bound else None,
          smolvla_votes=[r["action"] for r in actions],bilateral_pad_matches=pads,
          detached=bool(detachment),deposited=bool(deposit),full_parked_task=full)


def run(root, output):
    protocol = checked(root)
    files = fingerprints([root/"trial.json",Path(__file__)])
    results = [audit_one(root,j["tree"],mode,j["archive"],files)
               for j in protocol["trials"] for mode in j["order"]]
    totals = {}
    for mode in sorted({r["mode"] for r in results}):
        rows = [r for r in results if r["mode"]==mode]
        totals[mode] = dict(cases=len(rows),acquired=sum(r["acquired"] for r in rows),
                           full=sum(r["full_parked_task"] for r in rows),
                           terminal_errors=dict(collections.Counter(r.get("error") or r["status"] for r in rows)))
    save(output,dict(trials=results,totals=totals,inputs=files,
                     scope="Stationary physical simulation with actual feedback, not orchard driving or a new passed holdout."))
    print(json.dumps(totals),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--output",type=lambda s:Path(s).resolve(),required=True)
    a = p.parse_args()
    run(a.root,a.output)


if __name__=="__main__":
    main()
