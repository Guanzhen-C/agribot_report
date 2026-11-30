"""Replay treatment assignment, true exposure times, and matched physical outcomes."""

import argparse
from collections import Counter
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path

import numpy as np

from . import orchard_schedule_evidence as earlier
from .approach_capture import fingerprints,require_hashes
from .catalog import file_hash
from .heldout_results import unique
from .joint_stations import read,save
from .orchard_deadline_harvest import contact_budget
from .orchard_factorized_schedule import FACTORS,MAX_CLOCK_LAG_NS,SCHEMA,choice
from .orchard_pre_exposure_schedule import MAX_AGE_NS


@contextmanager
def verify_role(role):
    previous=earlier.screened_choice
    earlier.screened_choice=partial(choice,role=role)
    try:
        yield
    finally:
        earlier.screened_choice=previous


def fixed_banks(paths,output):
    source=fingerprints([Path(__file__),*paths])
    rows=[]
    for path in paths:
        cfg=read(path)
        require_hashes(cfg["inputs"])
        source |= cfg["inputs"]
        for trial in cfg["rows"]:
            s=trial.get("schedule")
            if s is None:
                continue
            rows.append(dict(source=str(path),tree=trial.get("tree",258),round=trial.get("round"),
                  choices={role:prediction(s,role) for role in FACTORS},original=s["chosen"]))
    save(output,dict(inputs=source,rows=rows,scope="Replay of planned candidate options at the same recorded view; "
         "these are not additional physical trials or completions."))
    print(json.dumps([dict(tree=r["tree"],round=r["round"],legal={k:v["within_original_age"] for k,v in r["choices"].items()})
                      for r in rows]),flush=True)


def prediction(s,role):
    q=choice(s["forecasts"],role)
    return dict(index=q["index"] if q else None,kind=q["kind"] if q else None,
                remaining_s=q["remaining_s"] if q else None,
                within_original_age=bool(q and q["remaining_s"]*1e9<=MAX_AGE_NS))


def joined(events,inputs):
    raw=[q for q in events if q["event"]=="native_optical_joint_sync" and q["accepted"]]
    matches=[q for q in events if q["event"]=="orchard_exposure_clock_join"]
    if len(matches)>2 or len({q["suffix"] for q in matches})!=len(matches):
        raise ValueError("Duplicated or invalid clock evidence")
    for q in matches:
        image=q["image_ns"]
        relevant=[r for r in raw if r["depth_stamp_ns"]==image and q["suffix"] in Path(r["frame"]).stem]
        if len(relevant)!=1:
            raise ValueError("A join must be linked to the current accepted camera frame")
        frame=Path(relevant[0]["frame"])
        if file_hash(frame)!=relevant[0]["sha256"]:
            raise ValueError("The accepted original exposure changed")
        with np.load(frame,allow_pickle=False) as f:
            stamp=int(f["depth_stamp_ns"])
        if (stamp!=image or q["elapsed_wall_ns"]<0 or
                (q["accepted"] and (q["before_ns"]<=0 or q["after_ns"]<max(stamp,q["before_ns"]) or
                 stamp-q["before_ns"]>MAX_CLOCK_LAG_NS))):
            raise ValueError("Freshness used a timestamp not produced by the actual simulator")
        inputs |= fingerprints([frame])
    return matches


def planning(events,s,role):
    event=unique(events,"orchard_factorized_planning")
    if s is None:
        return event
    if (event is None or event["factor_role"]!=role or [event["time_mask"],event["continuation"]]!=list(FACTORS[role]) or
            event["start_sim_ns"]>event["end_sim_ns"] or event["end_sim_ns"]>s["time_ns"] or
            event["elapsed_wall_ns"]<0 or event["path_alternatives"]!=len(s["forecasts"]) or
            event["counterfactual"]!={k:choice(s["forecasts"],k) for k in FACTORS}):
        raise ValueError("Actual planning and treatment receipts disagree")
    return event


def timing(events,schedule,clocks):
    anchors=[q for q in clocks if q["accepted"]]
    second=unique(events,"orchard_second_view_budget")
    checks=[q for q in events if q["event"]=="orchard_contact_budget"]
    if (clocks and schedule is None) or any(q["image_ns"]<=schedule["time_ns"] for q in anchors):
        raise ValueError("A canonical scene was accepted before scheduling")
    if second:
        ns=round(second["sim_time"]*1e9)
        if not anchors or anchors[0]["image_ns"]!=second["first_anchor_ns"] or ns<anchors[0]["after_ns"]:
            raise ValueError("The second-view budget lacks its accepted original anchor")
        expected=contact_budget([anchors[0]["image_ns"]],ns,second["remaining_work_s"])
        if (abs(second["available_s"]-expected["available_s"])>1e-9 or
                second["admitted"]!=expected["admitted"]):
            raise ValueError("The real simulator timestamp changed the decision to acquire a second view")
    for q in checks:
        stamps=[a["image_ns"] for a in anchors]
        if len(stamps)!=2 or q["checked_ns"]<anchors[-1]["after_ns"] or q["stamps_ns"]!=stamps:
            raise ValueError("A contact budget lacks both accepted original anchors")
        expected=contact_budget(stamps,q["checked_ns"],q["remaining_work_s"])
        if any(q[k]!=v for k,v in expected.items()):
            raise ValueError("The measured contact budget could not be reproduced")
    return second,checks


def stages(found,schedule,clocks):
    mobile,view=found["mobile"],found["view"]
    return dict(park=mobile.get("ingress") is not None,target=view["acquired"],planned=schedule is not None,
                selected=bool(schedule and schedule["chosen"]),
                two_exposures=len(clocks)==2 and all(q["accepted"] for q in clocks),
                bilateral=all(view["bilateral_pad_matches"]),deposited=bool(view["deposited"]),
                full_task=mobile["full_task"])


def evaluate(root,out):
    import torch
    from .orchard_prospective_trials import audit as audit_mobile
    from .orchard_terminal_live_trial import audit as audit_head

    doc=root/"protocol.json"
    regs=read(doc)
    require_hashes(regs["inputs"])
    if regs["schema"]!=SCHEMA:
        raise ValueError("Use only the role-factorized enrollment")
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False,parents=True)
    signed=regs["inputs"]|fingerprints([doc,Path(__file__)])
    rows=[]
    for r in regs["runs"]:
        folder=Path(r["branch"])
        require_hashes(r["inputs"])
        name=f"{r['case']}_{r['role']}"
        mobile=out/f"{name}_original.json"
        head=out/f"{name}_head.json"
        config=read(folder/"comparison.json")
        require_hashes(config["inputs"])
        role=r["role"]
        if config["factor_role"]!=role:
            raise ValueError("Wrong registered treatment ran")
        audit_mobile(folder,mobile)
        physics=read(mobile)
        signed |= fingerprints([mobile])|physics["inputs"]
        found,=physics["runs"]
        row={k:r[k] for k in ("case","tree","site","park","role","independent")}
        if found["status"]=="not_run":
            rows.append(row|dict(status="not_run",full_task=False))
            continue
        run=Path(found["view"]["directory"])
        raw=run/"harvest.json"
        bank=schedule=actual=overhead=None
        second=None
        checks=[]
        clocks=[]
        if raw.is_file():
            audit_head(folder,mobile,head)
            signed |= fingerprints([raw,head])|read(head)["inputs"]
            h=read(raw)["events"]
            f,b=earlier.forecast_evidence(h,config,signed)
            with verify_role(role):
                schedule,actual=earlier.scheduled_evidence(h,f,b)
            overhead=planning(h,schedule,role)
            clocks=joined(h,signed)
            second,checks=timing(h,schedule,clocks)
            bank={m:prediction(schedule,m) for m in FACTORS} if schedule else None
        final=found["mobile"]
        if (actual and [a["image_ns"] for a in clocks if a["accepted"]]!=actual["anchor_stamps_ns"] or
                final["full_task"] and (not actual or len(clocks)!=2 or not all(s["accepted"] for s in clocks))):
            raise ValueError("A reported full harvest escaped its certified route or timestamp join")
        rows.append(row|dict(status=found["outcome"],full_task=final["full_task"],error=final.get("error"),orig=str(mobile),
                    run=str(run),schedule=schedule,executed=actual,raw_choice=bank,clocks=clocks,planner_cost=overhead,
                    second_view=second,contact_budgets=checks,stages=stages(found,schedule,clocks)))
    stats={}
    for role in FACTORS:
        group=[r for r in rows if r["role"]==role]
        tested=[r for r in group if r["status"]!="not_run"]
        phases=Counter(k for r in tested for k,v in r["stages"].items() if v)
        stats[role]=dict(enrolled=len(group),attempted=len(tested),full_task=phases["full_task"],stages=phases,
                         enrolled_status=Counter(r["status"] for r in group))
    save(out/"verified.json",dict(inputs=signed,rows=rows,counts=stats,scope=regs["scope"]))
    print(json.dumps(stats),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("replay","audit"))
    p.add_argument("--root",type=lambda s:Path(s).resolve())
    p.add_argument("--input",type=lambda s:Path(s).resolve(),nargs="+")
    p.add_argument("--output",type=lambda s:Path(s).resolve(),required=True)
    a=p.parse_args()
    if a.mode=="replay" and a.input:
        fixed_banks(a.input,a.output)
    elif a.mode=="audit" and a.root:
        evaluate(a.root,a.output)
    else:
        p.error("Supply archived candidate banks or registered physical study")
