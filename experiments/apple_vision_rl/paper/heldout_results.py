"""Audit all invited orchard trees and both conditions from native event evidence."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .fruit_target import BIND_RADIUS_M
from .heldout_missions import MODE_ORDER, plans
from .joint_stations import read, save
from .stem_axis_mobile_result import chassis
from .terminal_stop import ANGULAR_STOP_RADPS, HEADING_RAD, LINEAR_STOP_MPS, POSITION_M, TRAVEL_M


def unique(rows, name, **equals):
    hits = [row for row in rows if row["event"]==name and all(row.get(k)==v for k,v in equals.items())]
    if len(hits)>1:
        raise ValueError(f"Multiple {name} events for {equals}")
    return hits[0] if hits else None


def native_pad_counts(contacts, model):
    counts = []
    for i in (1,2):
        target = {model+"::fruit::grasp_stem",f"hil_ackermann::manipulator_finger{i}::stem_soft_pad_collision"}
        counts.append(sum(set(pair)==target and math.isfinite(t) and abs(t-contacts["sim_time"])<=.30
                          for t,pair in contacts["contacts"].get(str(i),[])))
    return counts


def measured_leg(events, phase, start):
    observed = unique(events,"mobile_leg_observed",phase=phase)
    stopped = unique(events,"mobile_stationary_verified",phase=phase)
    brake = unique(events,"registered_arc_brake",phase=phase)
    if not all((observed,stopped,brake)):
        return None
    travel = math.dist(start[:2],observed["actual_pose"][:2])
    if (observed["position_error_m"]>POSITION_M or observed["angle_error_rad"]>HEADING_RAD or
            travel<TRAVEL_M or abs(travel-observed["travel_displacement_m"])>.010 or stopped["drift_m"]>.015):
        raise ValueError("The measured pose does not corroborate the claimed mobile leg")
    if phase=="mobile_with_cargo":
        settled = unique(events,"egress_brake_settled")
        if (settled is None or abs(settled["linear_speed"])>LINEAR_STOP_MPS or abs(settled["yaw_rate"])>ANGULAR_STOP_RADPS):
            raise ValueError("Missing independently verified cargo stop")
    return dict(position_error_m=observed["position_error_m"], heading_error_rad=observed["angle_error_rad"],
                travel_m=travel,drift_m=stopped["drift_m"],pose=observed["actual_pose"])


def audit_trial(root, registration, mode, exit_file):
    run = read(exit_file)
    require_hashes(run["inputs"])
    path = Path(run["dir"])
    if (registration["tree"],mode)!=(run["tree"],run["mode"]) or path.parent!=root/"runs":
        raise ValueError("Wrong attempt or condition in the registered directory")
    folder = Path(registration["protocol"]).parent
    plan = folder/"mobile_plan.json"
    spec, = read(plan)["routes"].values()
    sources = [p for p in [exit_file,path.with_suffix(".log"),path/"mission.json",path/"harvest.json",path/"nav_truth.jsonl",
                           path/"base_contacts.jsonl",path/"gazebo_harvest.mp4",path/"closing_feedback.jsonl",
                           path/"whole_task/visual_target_frame.npz"] if p.is_file()]
    result = dict(tree=registration["tree"],mode=mode,code=run["code"],site=spec["site"],context=spec["context"],
                  full_task=False,sources=fingerprints(sources))
    if not (path/"mission.json").exists() or not (path/"harvest.json").exists():
        if run["code"]==0:
            raise ValueError("Process returned success without motion evidence")
        return result|dict(stage="startup",error="No authoritative simulator report")
    mission, harvest = read(path/"mission.json"),read(path/"harvest.json")
    tracks = mission["manifest"]["mobile_research"]["contact_topics"]
    identity = mission["stem_alignment_study"]
    if identity["plan_sha256"]!=file_hash(plan) or identity["mode"]!=mode or mission["physical_can"]:
        raise ValueError("The mission is not the registered isolated comparison")
    events,h = mission["events"],harvest["events"]
    entry = measured_leg(events,"mobile_to_pickup",mission["initial_observed_base"]) if mission.get("initial_observed_base") else None
    result.update(stage="ingress" if entry else "startup_or_navigation",ingress=entry,error=mission.get("error"))
    bound = unique(h,"paper_visual_target_bound")
    model = None
    if bound:
        if bound["site"]!=spec["site"] or bound["measured_association_error_m"]>BIND_RADIUS_M:
            # A successful association to another fruit is still a failed registered target.
            return result|dict(stage="wrong_target",binding=bound)
        model = bound["model"]
        result.update(stage="correct_target",binding=bound)
        if spec["context"]:
            selection = unique(h,"vla_target_selected",model=model)
            if selection is None or selection["side"]!=spec["side"] or selection["requested_side"]!=spec["side"]:
                raise ValueError("Correct paired target must be selected by the requested VLA instruction")
    displacement = unique(h,"paper_stem_mobile_displacement")
    if displacement:
        if model is None or abs(displacement["actual_local_m"][1]-spec["delta_m"])>.0006 or displacement["mode"]!=mode:
            raise ValueError("Measured wrist challenge differs from the registered trial")
        result.update(stage="challenge",displacement_m=displacement["actual_local_m"][1])
    alignment = unique(h,"paper_stem_mobile_axis")
    if alignment:
        evidence = {alignment["frame"]:alignment["frame_sha256"]}
        if alignment.get("after_frame"):
            evidence[alignment["after_frame"]] = alignment["after_sha256"]
        require_hashes(evidence)
        result["sources"].update(evidence)
        result["alignment"] = alignment
    contact = unique(h,"stem_contacts_confirmed",model=model)
    bilateral = False
    if contact is not None:
        counts = native_pad_counts(contact,model)
        if not all(n>0 for n in counts) or displacement is None or contact["sim_time"]<displacement["sim_time"]:
            raise ValueError("The native stem/pad contact pairs are not confirmed")
        result.update(stage="bilateral_contact",bilateral_counts=counts)
        bilateral = True
    detached = unique(h,"stem_detached_from_tree",model=model)
    deposited = unique(h,"fruit_deposited",model=model)
    finished = unique(h,"vla_task_completed",model=model)
    release = unique(h,"task_policy_step",model=model,action="RELEASE",guard_state="over_tray",accepted=True)
    cargo = unique(events,"mobile_cargo_verified",model=model)
    allowed = None
    if detached and bilateral and detached["sim_time"]>=contact["sim_time"]:
        result["stage"] = "detached"
        if release and deposited and detached["sim_time"] < release["sim_time"] <= deposited["sim_time"]:
            result["stage"] = "deposited"
            allowed = model,int(release["sim_time"]*1e9)
    egress = measured_leg(events,"mobile_with_cargo",entry["pose"]) if entry else None
    contacts = chassis(path/"base_contacts.jsonl",tracks,allowed)
    context = unique(h,"paper_non_target_verified")
    clearance = unique(h,"paper_bilateral_clearance_verified")
    full = (run["code"]==0 and mission["status"]=="mobile_cargo_succeeded" and entry is not None and egress is not None and
            allowed is not None and finished is not None and finished["scripted_demonstration"] is False and
            (not spec["context"] or (context is not None and context["stable"] is True)) and
            (mode!="temporal" or (clearance is not None and clearance["passed"] is True)) and
            cargo is not None and cargo["inside"] is True and mission["harvested"]==[model] and
            contacts["instrumented"] and not contacts["unexpected"])
    if run["code"]==0 and not full:
        raise ValueError("Local success is missing complete raw target, contact, navigation or retention evidence")
    return result|dict(full_task=full,stage="complete" if full else result["stage"],egress=egress,
                       contacts=contacts,cargo=cargo,alignment_clearance=clearance)


def report(root, output):
    plan = plans(root)
    counts = Counter(r["status"] for r in plan["cohort"])
    rows = []
    for item in plan["cohort"]:
        if item["status"]!="scheduled":
            continue
        for mode in item["mode_order"]:
            path = root/"runs"/f"tree_{item['tree']:03d}_{mode}_exit.json"
            row = audit_trial(root,item,mode,path) if path.is_file() else dict(
                tree=item["tree"],mode=mode,stage="unmeasured",full_task=False)
            rows.append(row)
    by_mode = {mode:dict(scheduled=sum(r["mode"]==mode for r in rows),
                         stages=Counter(r["stage"] for r in rows if r["mode"]==mode)) for mode in MODE_ORDER}
    save(output,dict(inputs=fingerprints([Path(__file__),root/"trial_plan.json"]),cohort_counts=counts,by_mode=by_mode,attempts=rows))
    print(json.dumps(dict(cohort=counts,by_mode=by_mode,rows=[{k:r.get(k) for k in ("tree","mode","stage","error")} for r in rows])),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    report(a.study.resolve(),a.output.resolve())


if __name__=="__main__":
    main()
