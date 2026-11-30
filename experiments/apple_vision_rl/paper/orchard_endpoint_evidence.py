"""Recompute the controlled endpoint recovery from original simulated pose receipts."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_deadline_harvest import contact_budget
from .orchard_endpoint_repair import FINAL_M, FINAL_RAD, REPAIR_M, REPAIR_RAD, within
from .stem_match_plan import pose_gap


def verify_motion(events, backoff):
    plan = unique(events,"orchard_preplanned_backoff")
    anchors = unique(events,"paper_stem_temporal_anchors")
    outcome = unique(events,"orchard_switch_endpoint")
    command = unique(events,"orchard_switch_repair_command")
    budget = unique(events,"orchard_contact_budget",phase="endpoint_repair")
    actions = unique(events,"advance_direction_executed")
    if any(x is None for x in (plan,anchors,outcome,command,budget,actions)):
        raise ValueError("Controlled result has incomplete pose or time evidence")
    goal = outcome["expected_tcp"]
    if not np.array_equal(goal,plan["expected_tcp"]) or not np.array_equal(goal,command["target"]):
        raise ValueError("Original switch target was changed")
    axial = Rotation.from_quat(goal[3:]).inv().apply(np.subtract(plan["predicted_tcp"][:3],goal[:3]))
    if (plan["requested_m"]!=backoff or not np.allclose(axial,plan["predicted_axial_m"],atol=1e-10,rtol=0) or
            abs(axial[2]+backoff)>.0006 or np.linalg.norm(axial[:2])>.0006):
        raise ValueError("Planned shift did not match the frozen challenge")
    first = pose_gap(outcome["initial_tcp"],goal)
    repair_start = pose_gap(command["before_tcp"],goal)
    final = pose_gap(actions["actual_tcp"],goal)
    if (within(first,FINAL_M,FINAL_RAD) or within(repair_start,FINAL_M,FINAL_RAD) or
            not within(first,REPAIR_M,REPAIR_RAD) or not within(repair_start,REPAIR_M,REPAIR_RAD) or
            not within(final,FINAL_M,FINAL_RAD)):
        raise ValueError("The bounded disturbance or the original final acceptance gate did not reproduce")
    for key,value in (("initial_error",first),("final_error",final)):
        if not np.allclose(outcome[key],value,atol=1e-10,rtol=0):
            raise ValueError("Reported endpoint error differs from the captured poses")
    if not (outcome["passed"] and outcome["repair"]=="measured_cartesian" and
            command["tolerance"]==[FINAL_M,FINAL_RAD] and len(command["measured_joints"])==8 and
            np.isfinite(command["measured_joints"]).all()):
        raise ValueError("Missing measured repair with the original tolerance")
    stamps = [a["stamp"] for a in anchors["anchors"]]
    independent = contact_budget(stamps,budget["checked_ns"],budget["remaining_work_s"])
    if (not independent["admitted"] or not budget["admitted"] or stamps!=budget["stamps_ns"] or
            not np.isclose(independent["slack_s"],budget["slack_s"]) or
            not plan["sim_time"]*1e9<min(stamps)<max(stamps)<budget["checked_ns"] or
            not budget["sim_time"]<=command["sim_time"]<=outcome["sim_time"]<=actions["sim_time"]):
        raise ValueError("Switch perturbation or recovery violated the measured camera lifetime")
    return dict(error_m_rad=dict(initial=first,repair_start=repair_start,corrected=final),
                predicted_wrist_delta_m=axial.tolist(),checked_reserve_s=independent["slack_s"],
                gate_m_rad=[FINAL_M,FINAL_RAD])


def audit(root,output):
    p,q = root/"preplanned.json",root/"verified_pairs.json"
    spec,source = read(p),read(q)
    require_hashes(spec["inputs"]|source["inputs"])
    row, = source["runs"]
    run = Path(row["view"]["directory"])
    path = run/"harvest.json"
    events = read(path)["events"]
    data = verify_motion(events,spec["backoff_m"])
    end = row["mobile"]
    data.update(tree=row["tree"],method=row["method"],full_task=end["full_task"],jaw_contacts=end["bilateral"],
                loaded_distance_m=end["egress"]["travel_m"] if end.get("egress") else None,
                payload=end.get("cargo"),unexpected_chassis_contacts=end["contacts"]["unexpected"],
                inputs=fingerprints([p,q,path,Path(__file__)])|source["inputs"],
                scope="One deliberate switch displacement on a known tree, not a prospective harvest success")
    save(output,data)
    print(json.dumps({k:data[k] for k in ("tree","error_m_rad","full_task","loaded_distance_m")}),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=lambda x:Path(x).resolve(),required=True)
    parser.add_argument("--output",type=lambda x:Path(x).resolve(),required=True)
    args = parser.parse_args()
    audit(args.root,args.output)
