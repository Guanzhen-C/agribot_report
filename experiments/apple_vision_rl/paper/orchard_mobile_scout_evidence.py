"""Audit real simulated driving, frozen wrist actions, contacts and payload retention."""

import argparse
import json
import math
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .heldout_results import measured_leg, native_pad_counts, unique
from .joint_stations import read, save
from .orchard_anchor_route_value import infer
from .orchard_matched_fixture_value import model_from
from .orchard_mobile_scout import SCHEMA
from .orchard_scout_policy import choose
from .stem_axis_mobile_result import chassis


def command_receipts(path, events):
    with path.open() as stream:
        motion=[r for line in stream if (r:=json.loads(line))["permitted"] and r["drive_command"][0]>0.]
    out={}
    for phase in ("mobile_to_pickup","mobile_with_cargo"):
        following=unique(events,"following",phase=phase)
        brake=unique(events,"registered_arc_brake",phase=phase)
        if following is None or brake is None:
            continue
        # Node clocks can be stale during exclusive drive. The brake records advancing odometry time.
        end=brake["source_stamp_sec"]
        rows=[]
        for r in motion:
            t=r["sim_time_sec"]
            if t>end:
                break
            if rows and t-rows[-1]["sim_time_sec"]>.25:
                rows=[]
            rows.append(r)
        earliest, latest=(rows[0],rows[-1]) if rows else ({}, {})
        if (len(rows)<5 or any(r["drive_source"]=="nav" for r in rows) or
                not earliest["sim_time_sec"]<latest["sim_time_sec"]<=end or end-latest["sim_time_sec"]>.25):
            raise ValueError("No independently recorded guarded positive commands for a claimed drive leg")
        out[phase]=dict(positive_records=len(rows),first_s=earliest["sim_time_sec"],last_s=latest["sim_time_sec"],
                       movement_m=math.dist(earliest["pose"][:2],latest["pose"][:2]))
    return out


def audit(root,out):
    path=root/"protocol.json"
    locked=read(path)
    if locked["schema"]!=SCHEMA:
        raise ValueError("Use the original mobile study")
    native=read(Path(locked["stationary"]))
    signed=locked["inputs"]|fingerprints([path,Path(__file__)])
    require_hashes(signed)
    mode="fitted_q"
    model=model_from(Path(native["weights"][mode]))
    rows=[]
    for profile in locked["profiles"]:
        d=root/profile
        receipt=root/(profile+".json")
        raw=read(receipt)
        require_hashes(raw["inputs"])
        signed|=raw["inputs"]|fingerprints([receipt])
        result=dict(profile=profile,process_exit=raw["process_exit"],full_task=False)
        rows.append(result)
        if not (d/"mission.json").is_file():
            result["stage"]="startup"
            continue
        m, h=read(d/"mission.json"),read(d/"harvest.json")["events"]
        if (m["physical_can"] or m["shared_scout_mobile"]["fixture"]!=profile or
                m["shared_scout_mobile"]["sha256"]!=fingerprints([path])[str(path)] or
                m["shared_scout_mobile"]["weights"]!=native["weights"] or
                m["manifest"]["paper_target_site"]!=native["job"]["site"]):
            raise ValueError("Different physical assignment, checkpoint or target in a mobile receipt")
        events=m["events"]
        contacts=m["manifest"]["mobile_research"]["contact_topics"]
        target,=m["manifest"]["pickup_stops"][0]["target_models"]
        ingress=measured_leg(events,"mobile_to_pickup",m["initial_observed_base"]) if m.get("initial_observed_base") else None
        egress=measured_leg(events,"mobile_with_cargo",m["parked_observed_base"]) if m.get("parked_observed_base") else None
        result.update(status=m["status"],error=m.get("error"),ingress=ingress,egress=egress,
                      measured_comms=command_receipts(d/"nav_truth.jsonl",events))
        closed=unique(h,"task_policy_step",action="CLOSE",model=target,accepted=True)
        ramp=unique(h,"native_anchor_ramp_issued")
        learn=unique(h,"native_scout_choice")
        confirmed=unique(h,"native_scout_confirm_decision")
        observed=unique(h,"native_anchor_route_measured",role=profile)
        physical=unique(h,"native_scout_fixture",profile=profile)
        pads=unique(h,"stem_contacts_confirmed",model=target)
        deposit=unique(h,"fruit_deposited",model=target)
        detach=unique(h,"stem_detached_from_tree",model=target)
        finish=unique(h,"vla_task_completed",model=target,scripted_demonstration=False)
        stow=unique(h,"task_action_executed",action="STOW",model=target)
        release=unique(h,"task_policy_step",action="RELEASE",model=target,accepted=True)
        cargo=unique(events,"mobile_cargo_verified",model=target)
        actual=None
        agrees=False
        if learn:
            actual=choose(learn["choices"],mode,{mode:model})
            scores={s:infer(model,row["features"]) for s,row in learn["choices"].items()}
            if (actual!=learn["side"] or set(scores)!=set(learn["scores"]) or
                    any(abs(f-learn["scores"][s])>1e-6 for s,f in scores.items()) or learn["inputs"] not in signed):
                raise ValueError("Raw mobile wrist action and frozen scores diverge")
            armed=unique(h,"native_scout_admission")
            if actual and (not armed or actual not in armed["admitted"] or not physical):
                raise ValueError("Unregistered physical view motion")
            agrees=bool(confirmed and confirmed["side"]==actual and confirmed["agreement"] and confirmed["value"]>0)
        pairs=native_pad_counts(pads,target) if pads else [0,0]
        permitted=((target,int(release["sim_time"]*1e9)) if release and detach and deposit and all(pairs) and
                   detach["sim_time"]<release["sim_time"]<=deposit["sim_time"] else None)
        feedback=chassis(d/"base_contacts.jsonl",contacts,permitted)
        navigation=m["navigation"]
        cargo_checked=bool(cargo and cargo["inside"] and m["harvested"]==[target])
        base_complete=bool(ingress and egress and len(result["measured_comms"])==2 and len(navigation)==2 and
                           all(e["status"]=="succeeded" and e["path_map_clear"] for e in navigation))
        proof_complete=bool(actual and agrees and observed and 0.<observed["elapsed_s"]<=8. and
                            closed and closed["policy"]=="SmolVLA" and ramp and 0.<ramp["age_s"]<=10. and
                            permitted and finish and stow and
                            closed["sim_time"]<=ramp["sim_time"]<=pads["sim_time"]<=detach["sim_time"]<=
                            deposit["sim_time"]<=stow["sim_time"]<=finish["sim_time"])
        full=bool(m["status"]=="mobile_cargo_succeeded" and base_complete and proof_complete and cargo_checked and
                  feedback["instrumented"] and not feedback["unexpected"])
        if raw["process_exit"]==0 and not full:
            result["verification_error"]="Simulator exit requires independent drive, contact and retention proof"
        result.update(choice=actual,matched_frames=observed,pad_counts=pairs,closed=bool(ramp),deposited=bool(deposit),
                      stowed=bool(stow),cargo=cargo,base_contacts=feedback,full_task=full and raw["process_exit"]==0)
    save(out,dict(inputs=signed,rows=rows,scope="Annotated fruit in private Gazebo. Includes failed arrivals, native "
         "pregrasp stops and non-custody outcomes. No field or blind mobile validation."))
    print(json.dumps([{k:r.get(k) for k in ("profile","status","error","choice","pad_counts","full_task",
                                           "verification_error")} for r in rows]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    audit(a.root,a.output)
