"""Reissue the locked anchor bank with an explicit stationary first view."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from . import orchard_anchor_route_bank as bank
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


REVISION = "stationary-first-view-and-checked-retiming-v1"


def prepare(previous, root):
    old = read(previous)
    if old["schema"]!=bank.SCHEMA or old.get("revision"):
        raise ValueError("Reissue the original route menu without changing its enrollment")
    signed = old["inputs"]|fingerprints([previous,Path(__file__)])
    require_hashes(signed)
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",old|dict(inputs=signed,revision=REVISION,previous=str(previous),
         reason="Preserve the explicitly stationary first exposure and score invalid path timestamps as planning vetoes. "
                "No changed posing, phase-time limits or label rule."))
    print(json.dumps(dict(trees=len(old["jobs"]),source=str(previous))),flush=True)


def sample(arm, pick, fixture, poses, base, out, first, at):
    from agribot_hil_apple.harvest import pose
    from .approach_trial import snapshot
    from .chain_oracle import finish_state
    from .orchard_deadline_harvest import matching_state, plan_duration
    from .orchard_oblique_views import trajectory_record

    begin, wall = arm.get_clock().now().nanoseconds,time.monotonic_ns()
    row = dict(goals=poses,status="planning",begin_ns=begin,wall_start_ns=wall,frames={})
    at(poses[-1])
    state = arm.state()
    legs = []
    try:
        for i, goal in enumerate(poses):
            if i==0 and np.allclose(goal,poses[-1],atol=1e-9,rtol=0):
                legs.append((state,None,0.))
                continue
            track = arm.cartesian(state,pose(goal[:3],goal[3:]))
            duration = plan_duration(track)
            legs.append((state,track,duration))
            state = finish_state(track,state)
    except (RuntimeError,TimeoutError,ValueError) as error:
        return row|dict(status="planner_rejected",error=str(error))
    row["legs"] = [trajectory_record(p) if p is not None else None for _,p,_ in legs]
    row["stationary_first"] = legs[0][1] is None
    reserve = sum(d+.31 for _,p,d in legs[:-1] if p is not None)+1.24
    row["reserved_s"] = reserve
    if (arm.get_clock().now().nanoseconds-begin+round(reserve*1e9)>bank.T_SIM_NS or
            time.monotonic_ns()-wall>=bank.T_WALL_NS):
        return row|dict(status="budget_rejected")
    returned, reached = False,0
    stamps = first["matched_ns"]
    try:
        for name,goal,(before,track,_) in zip(("first","second","terminal","restored"),poses,legs,strict=True):
            if not matching_state(before,arm.state()):
                raise RuntimeError("A planned leg does not start at the measured joint state")
            if track is not None:
                arm.execute(track)
            actual = at(goal)
            reached += 1
            if name=="restored":
                row["restored_pose"] = actual
                returned = True
                break
            s = snapshot(pick,out/(name+".npz"),goal[:3],stamps)
            at(goal)
            stamps = s["matched_ns"]
            row["frames"][name] = s
            if name=="terminal":
                row["frame_end_ns"] = max(stamps)
                row["elapsed_s"] = (max(stamps)-begin)*1e-9
                row["elapsed_wall_s"] = (time.monotonic_ns()-wall)*1e-9
                row["truth_at_terminal"] = fixture.measure()
        row["status"] = ("measured" if row["elapsed_s"]<=bank.T_SIM_NS*1e-9 and
                         row["elapsed_wall_s"]<=bank.T_WALL_NS*1e-9 else "motion_budget_exceeded")
    except (RuntimeError,TimeoutError,ValueError) as error:
        row["status"], row["error"] = "lost_common_pose",str(error)
    return row|dict(returned=returned,reached_legs=reached,base=base)


def run(root, cfg, ident, output, limit):
    bank.isolated()
    if cfg["schema"]!=bank.SCHEMA or cfg["revision"]!=REVISION:
        raise ValueError("This launch requires the separate, sealed reissued bank")
    require_hashes(cfg["inputs"])
    original, spec = bank.sample_branch, bank.__spec__
    try:
        bank.sample_branch, bank.__spec__ = sample, __spec__
        if ident:
            bank.worker(cfg,ident,output)
        else:
            bank.record(root,cfg,limit)
    finally:
        bank.sample_branch, bank.__spec__ = original,spec


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","record","worker"))
    for v in ("root","previous","output"):
        p.add_argument("--"+v,required=v=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--job")
    p.add_argument("--limit",type=int)
    a = p.parse_args()
    if a.command=="freeze":
        prepare(a.previous,a.root)
    else:
        run(a.root,read(a.root/"protocol.json"),a.job,a.output,a.limit)
