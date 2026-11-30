"""Check whole-route comparison evidence without calling any robot interface."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_stations import read, save


PHASES = ("vla_target_selected","paper_stem_mobile_displacement","stem_contacts_confirmed",
          "stem_detached_from_tree","fruit_deposited","vla_task_completed","paper_non_target_verified")
TRAY = {f"hil_ackermann::base_link::cargo_{side}_collision" for side in ("floor","front","rear","left","right")}


def tray_contact(pair, stamp, payload_release):
    if payload_release is None:
        return False
    target, start = payload_release
    if stamp<start:
        return False
    fruit = {target+"::fruit::"+name for name in ("fruit_body","grasp_stem")}
    a,b = pair
    return a in fruit and b in TRAY or b in fruit and a in TRAY


def chassis(path, permitted, payload_release=None):
    counts,unexpected,cargo = Counter(),Counter(),Counter()
    if path.is_file():
        with path.open() as stream:
            for line in stream:
                msg = json.loads(line)
                counts[msg["topic"]] += 1
                for pair in msg["pairs"]:
                    if tray_contact(pair,msg["sim_ns"],payload_release):
                        cargo[tuple(pair)] += 1
                    elif not any(x.endswith("::ground_collision") for x in pair):
                        unexpected[tuple(pair)] += 1
    result = dict(messages=dict(counts),instrumented=bool(permitted) and set(counts)==set(permitted),
                  unexpected=[dict(pair=pair,count=count) for pair,count in unexpected.items()])
    if payload_release is not None:
        result["expected_payload_contacts"] = [dict(pair=pair,count=count) for pair,count in cargo.items()]
    return result


def trial(run, plan_path, plan, name, code, *, verified_payload_contacts=False):
    files = [p for p in (run/"mission.json",run/"harvest.json",run/"base_contacts.jsonl",run/"nav_truth.jsonl",
                         run/"gazebo_harvest.mp4",run/"arm_commands.jsonl",run/"map_preflight.json")
             if p.is_file()]
    if not (run/"mission.json").is_file() or not (run/"harvest.json").is_file():
        return dict(mode=name,code=code,status="no mission report",full_task=False,sources=fingerprints(files))
    mission = read(run/"mission.json")
    ledger = mission["stem_alignment_study"]
    if ledger["mode"]!=name or ledger["plan_sha256"]!=file_hash(plan_path) or mission["physical_can"]:
        raise ValueError("Run is not the registered isolated mode")
    events = read(run/"harvest.json")["events"]
    index = 0
    target = None
    phase_events = []
    for e in events:
        if index==len(PHASES) or e["event"]!=PHASES[index]:
            continue
        if e["event"]==PHASES[0]:
            if e["site"]!=plan["site"] or e["side"]!=e["requested_side"]:
                raise ValueError("Unexpected target chose a different fruit")
            target = e["model"]
        elif e["event"]==PHASES[1] and (abs(e["actual_local_m"][1]-plan["delta_m"])>.0006 or e["mode"]!=name):
            raise ValueError("The recorded correction comparison changed its challenge")
        elif "model" in e and e["model"]!=target:
            raise ValueError("The arm event used a different fruit")
        if e["event"]=="vla_task_completed" and e["scripted_demonstration"]:
            raise ValueError("A scripted teacher does not prove VLA execution")
        phase_events.append(e)
        index += 1
    care = [r for r in events if r["event"]=="paper_stem_mobile_axis"]
    for event in care:
        for key in ("frame","after_frame"):
            if key in event:
                path = Path(event[key])
                require_hashes({str(path):event["frame_sha256" if key=="frame" else "after_sha256"]})
                files.append(path)
    cargo = next((e for e in mission["events"] if e["event"]=="mobile_cargo_verified"),None)
    allowed = None
    if (verified_payload_contacts and index>=5 and cargo is not None and cargo["inside"] and cargo["model"]==target):
        commands = [e for e in events if e["event"]=="task_policy_step" and e.get("action")=="RELEASE" and
                    e.get("guard_state")=="over_tray" and e.get("accepted") and e.get("model")==target]
        if len(commands)==1 and phase_events[3]["sim_time"]<commands[0]["sim_time"]<=phase_events[4]["sim_time"]:
            allowed = target, int(commands[0]["sim_time"]*1e9)
    tracks = mission["manifest"]["mobile_research"]["contact_topics"]
    mobile_feedback = chassis(run/"base_contacts.jsonl",tracks,allowed)
    phases = mission["navigation"]
    full = (code==0 and mission["status"]=="mobile_cargo_succeeded" and index==len(PHASES)
            and mission["harvested"]==[target] and phase_events[-1]["stable"] and len(phases)==2
            and all(p["status"]=="succeeded" for p in phases)
            and cargo is not None and cargo["model"]==target and cargo["inside"]
            and mobile_feedback["instrumented"] and not mobile_feedback["unexpected"])
    if code==0 and not full:
        raise ValueError("Process exit alone does not verify the complete mission")
    legs = {}
    start = mission.get("initial_observed_base")
    for e in mission["events"]:
        if e["event"]!="mobile_leg_observed":
            continue
        end = e["actual_pose"]
        if start is not None and abs(math.dist(start[:2],end[:2])-e["travel_displacement_m"])>.010:
            raise ValueError("Observed leg does not agree with its endpoints")
        legs[e["phase"]] = {key:e[key] for key in ("actual_pose","travel_displacement_m","position_error_m","angle_error_rad")}
        start = end
    return dict(mode=name,code=code,status=mission["status"],error=mission.get("error"),model=target,
                phase_events=phase_events,adjustments=care,full_task=full,observed_legs=legs,
                cargo=cargo,contacts=mobile_feedback,sources=fingerprints(files))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan","unadjusted","corrected","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--unadjusted-code",type=int,required=True)
    p.add_argument("--corrected-code",type=int,required=True)
    a = p.parse_args()
    plan = read(a.plan)
    require_hashes(plan["inputs"])
    if a.output.exists():
        raise FileExistsError(a.output)
    control = trial(a.unadjusted,a.plan,plan,"unadjusted",a.unadjusted_code)
    active = trial(a.corrected,a.plan,plan,"visual_correction",a.corrected_code)
    save(a.output,dict(source=fingerprints((a.plan,)),control=control,active=active))
    print(json.dumps([{k:r.get(k) for k in ("mode","code","status","error","full_task","observed_legs")}
                      for r in (control,active)]))


if __name__=="__main__":
    main()
