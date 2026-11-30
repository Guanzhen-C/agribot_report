"""Measure missed VLA proposals against independent stem-contact witnesses, offline only."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ..continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_GAP_M
from .approach_capture import fingerprints, require_hashes
from .audit_orchard_approach_progress import registered_point, truth_for
from .joint_stations import read, save


MEANINGFUL_PROGRESS_M = .010
CLOSE_NEIGHBORHOOD_M = .070


def analyze_batch(candidates, measured, target, command):
    forecasts = np.asarray(candidates["actions_before_dispatch"],dtype=float)
    if forecasts.shape!=(candidates["count"],HORIZON,7) or not np.isfinite(forecasts).all():
        raise ValueError("Invalid original candidate bank")
    n = len(forecasts)
    states = {r["candidate"]:r for r in candidates["kinematic"]}
    tested = {r["candidate"]:r for r in candidates["collision"]}
    if set(states)!=set(range(n)) or not set(tested)<=set(states):
        raise ValueError("Incomplete native candidate receipts")
    stamp = np.asarray(measured,dtype=float)
    distances = np.linalg.norm(stamp[:3]+forecasts[:,:EXECUTE_STEPS,:3].cumsum(axis=1)-target,axis=2)
    initial = float(np.linalg.norm(stamp[:3]-target))
    row = dict(distance_before_m=initial,issued=bool(command.get("issued")),chosen=None,
               candidates=[],better_kinematic_unchecked=[],better_collision_certified=[])
    selected = candidates["selected"]
    if row["issued"]:
        if type(selected) is not int or not np.array_equal(forecasts[selected],command["actions"]):
            raise ValueError("Issued commands must be the unchanged selected model sample")
        steps = len(command["execution"]["segments"])
        if not 1<=steps<=tested[selected]["collision_checked_segments"]<=EXECUTE_STEPS:
            raise ValueError("Dispatched prefix exceeds its collision certificate")
        row["chosen"] = dict(candidate=selected,steps=steps,distance_m=float(distances[selected,steps-1]))
    for i,actions in enumerate(forecasts):
        allowed = states[i].get("timed_segments",0)
        certified = tested.get(i,{}).get("collision_checked_segments",0)
        if not 0<=certified<=allowed<=EXECUTE_STEPS:
            raise ValueError("Collision-checked segments cannot exceed timing-possible segments")
        nearest = float(distances[i,:allowed].min()) if allowed else None
        closure = actions[:allowed,6]<min(.75*MAX_GAP_M,stamp[7]-.001)
        near_closure = bool(np.any(closure & (distances[i,:allowed]<CLOSE_NEIGHBORHOOD_M)))
        row["candidates"].append(dict(candidate=i,timed=allowed,certified=certified,
            collision_result=("admitted_prefix" if certified else "refused" if i in tested else "not_queried"),
            closest_timing_endpoint_m=nearest,clear_close=bool(closure.any()),closure_near_witness=near_closure))
        if not row["issued"] or i==selected:
            continue
        steps = row["chosen"]["steps"]
        if allowed<steps or row["chosen"]["distance_m"]-distances[i,steps-1]<MEANINGFUL_PROGRESS_M:
            continue
        if certified>=steps:
            row["better_collision_certified"].append(i)
        elif i not in tested:
            row["better_kinematic_unchecked"].append(i)
    return row


def audit(root,witness,explicit):
    outcome,protocol,lineage = [root/name for name in ("joint_state_trial.json","protocol.json","native_joint_lineage.json")]
    result,config,verified = [read(p) for p in (outcome,protocol,lineage)]
    if config.get("moveit_collision_mode","enforce")!="enforce" or not verified["certified_native_requests"]:
        raise ValueError("Do not compare unaudited or collision-bypassed actions")
    require_hashes(result["inputs"]|config["inputs"]|verified["inputs"])
    truth = truth_for(result["site"],witness,explicit)
    if truth is None:
        return None
    park,target,raw_base,pins = truth
    if not np.allclose(park,config["park"],atol=1.e-6,rtol=0.):
        raise ValueError("Independent witness and model run use different nominal sites")
    captured = root/"audit_actual_base_pose.json"
    aligned = captured.is_file()
    if aligned:
        target = registered_point(target,raw_base,read(captured)["base_in_world"])
        pins |= fingerprints([captured])
    target = np.asarray(target)
    rows = []
    evidence = [outcome,protocol,lineage]
    for path in sorted(root.glob("chunk_????_candidates.json")):
        stem = path.name.removesuffix("_candidates.json")
        packets,command = root/(stem+".npz"),root/(stem+".json")
        picked = read(path)
        with np.load(packets,allow_pickle=False) as data:
            if int(data["sampled_ns"])!=picked["joint_observation"]["stamp_ns"]:
                raise ValueError("Candidate group is from a different measured frame")
            rows.append(dict(stamp_ns=int(data["sampled_ns"]))|analyze_batch(picked,data["measured"],target,read(command)))
        evidence.extend([path,packets,command])
    if sum(len(x["candidates"]) for x in rows)!=verified["certified_native_requests"]:
        raise ValueError("Candidate grouping changed after independent native certification")
    counts = Counter()
    for b in rows:
        counts["frames"] += 1
        counts["issued"] += b["issued"]
        counts["frames_with_better_unchecked"] += bool(b["better_kinematic_unchecked"])
        counts["frames_with_better_certified"] += bool(b["better_collision_certified"])
        counts["frames_with_sampled_close"] += any(c["clear_close"] for c in b["candidates"])
        counts["frames_with_sampled_close_near_witness"] += any(c["closure_near_witness"] for c in b["candidates"])
    return dict(site=result["site"],run=str(root),inputs=pins|fingerprints(evidence),
                alignment="actual_pose" if aligned else "nominal_pose_only",counts=dict(counts),rows=rows)


def run(a):
    roots = sorted({p.parent for folder in a.run for p in folder.rglob("native_joint_lineage.json")})
    cases = [c for path in roots if (c:=audit(path,a.witness,a.explicit)) is not None]
    if not cases:
        raise ValueError("No finished independently certified model run with a matching stem witness")
    save(a.out,dict(cases=cases,meaningful_progress_m=MEANINGFUL_PROGRESS_M,closure_neighborhood_m=CLOSE_NEIGHBORHOOD_M,
        scope="Retrospective matched action-prefix diagnostic; no target information or ranks go to the runtime. "
              "Unknown collision status is not a successful candidate."))
    print(json.dumps([{k:r[k] for k in ("site","run","alignment","counts")} for r in cases]),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda value:Path(value).resolve()
    p.add_argument("--run",type=path,action="append",required=True)
    p.add_argument("--witness",type=path,required=True)
    p.add_argument("--explicit",type=path)
    p.add_argument("--out",type=path,required=True)
    run(p.parse_args())
