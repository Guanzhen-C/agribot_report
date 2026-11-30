"""Recompute timing admission and preserve separate stationary evidence."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_pre_exposure_schedule import (MAX_AGE_NS, METHOD, PREVIEW_MARGIN_S, ROLES,
                                           WRIST_MODE, remaining, screened_choice)


def forecast_evidence(events,config,signed):
    from .terminal_view_online import load,output_scores

    source=unique(events,"online_terminal_forecast_choice")
    if not source:
        return None,[]
    bank=[v for v in source["measurements"] if v.get("complete") and "learned_score" in v]
    model=source["source_model"]
    if model!=config["checkpoints"]:
        raise ValueError("A different forecast checkpoint ran in a matched trial")
    require_hashes(source["early_frames"]|model)
    signed |= source["early_frames"]|model
    nets,width=load(model)
    scores=np.mean([output_scores(f,bank,width) for f in nets],axis=0)
    if (len(bank)<2 or not np.allclose(scores,[v["learned_score"] for v in bank],rtol=0.,atol=1e-7) or
            max(bank,key=lambda x:(x["learned_score"],-x["index"]))["index"]!=source["choice"]):
        raise ValueError("The original model preference cannot be reproduced")
    return source,bank


def scheduled_evidence(events,source,bank):
    schedule=unique(events,"orchard_pre_exposure_schedule")
    if schedule is None:
        return None,None
    if (source is None or schedule["source_choice"]!=source["choice"] or
            schedule["max_age_ns"]!=MAX_AGE_NS or schedule["preview_margin_s"]!=PREVIEW_MARGIN_S):
        raise ValueError("Schedule changed the registered forecast or horizon")
    live={x["index"]:x for x in bank}
    checked=schedule["forecasts"]
    keys={(r["index"],r["kind"]) for r in checked}
    if len(keys)!=len(checked) or set(r["index"] for r in checked)!=set(live):
        raise ValueError("The audit omitted a previously evaluated model direction")
    for r in checked:
        x=live[r["index"]]
        if r["score"]!=x["learned_score"] or r["direction"]!=x["world_direction"]:
            raise ValueError("A different learned action was substituted")
        if not r["certified"]:
            continue
        secs=remaining(schedule["provisional_second_s"],r["switch_s"],r["advance_s"])
        if (not math.isclose(r["remaining_s"],secs,abs_tol=1e-9,rel_tol=0.) or
                not math.isclose(r["headroom_s"],MAX_AGE_NS*1e-9-secs,abs_tol=1e-9,rel_tol=0.) or
                r["labels"]!=[1]*4 or (r["kind"]=="continue" and
                (r["switch_s"]!=0 or r["continue_labels"]!=[1]*4))):
            raise ValueError("The certified reserve or the exact action proof changed")
    actual=screened_choice(checked)
    if actual!=schedule["chosen"]:
        raise ValueError("The recorded sequence was not the best checked admissible choice")
    second=unique(events,"orchard_second_view_budget")
    evidence=unique(events,"paper_stem_temporal_anchors")
    executed=unique(events,"orchard_scheduled_advance_executed")
    if actual is None and (second or evidence or executed):
        raise ValueError("Optical motion occurred after rejecting all schedules")
    if second and (not math.isclose(second["remaining_work_s"],actual["remaining_s"],abs_tol=1e-9,rel_tol=0.) or
                   second["first_anchor_ns"]<=schedule["time_ns"] or
                   second["admitted"]!=(round(second["available_s"]*1e9)>=math.ceil(actual["remaining_s"]*1e9))):
        raise ValueError("The actual timestamp no longer gives the recorded admission")
    if evidence:
        a,b=evidence["anchors"]
        if not second or not second["admitted"] or schedule["time_ns"]>=a["stamp"] or a["stamp"]>=b["stamp"]:
            raise ValueError("The actual fresh exposure clocks did not follow the frozen schedule")
    if executed:
        if not evidence or (executed["index"],executed["kind"])!=(actual["index"],actual["kind"]):
            raise ValueError("A different action ran after fresh camera evidence")
        if executed["anchor_stamps_ns"]!=[a["stamp"],b["stamp"]]:
            raise ValueError("The executed schedule used different raw frame indices")
        if (unique(events,"advance_direction_executed") is not None)!=(actual["kind"]=="switch"):
            raise ValueError("Canonical continuation must not report a switch that did not execute")
    return schedule,executed


def run(root,out):
    import torch

    from .live_mechanical_audit import audit_one
    from .live_mechanical_wrist import sensor_reprojected_click
    from .orchard_terminal_live_trial import audit as terminal_audit
    from .wrist_view_geometry import depth_cue

    p=root/"protocol.json"
    cfg=read(p)
    require_hashes(cfg["inputs"])
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    signed=cfg["inputs"]|fingerprints([p,Path(__file__)])
    rows=[]
    for r in cfg["runs"]:
        branch=Path(r["branch"])
        require_hashes(r["inputs"])
        tree=cfg["tree"]
        where=branch/f"tree_{tree:03d}"/METHOD
        exit_file=where/"runs"/f"tree_{tree:03d}_{WRIST_MODE}.exit.json"
        common=dict(round=r["round"],role=r["role"],started=exit_file.is_file())
        if not common["started"]:
            rows.append(common)
            continue
        original=audit_one(where,tree,WRIST_MODE,cfg["archive"],signed)
        loc=Path(original["directory"])
        raw=loc/"harvest.json"
        if not raw.is_file():
            rows.append(common|dict(mission=False,evidence=original))
            continue
        report=read(loc/"mission.json")
        if report["navigation"] or report["physical_can"]:
            raise ValueError("This is not a mobile or hardware trial")
        events=read(raw)["events"]
        comp=read(branch/"comparison.json")
        require_hashes(comp["inputs"])
        first,bank=forecast_evidence(events,comp,signed)
        schedule,executed=scheduled_evidence(events,first,bank)
        if r["role"]=="top_score" and schedule:
            raise ValueError("A pre-screened run cannot be counted as the unmodified control")
        aim=unique(events,"orchard_measured_aim_only")
        anchor=unique(events,"paper_stem_temporal_anchors")
        post=unique(events,"paper_stem_post_vla_recheck")
        frame=loc/"whole_task/visual_target_frame.npz"
        if aim:
            old=cfg["archive"]
            if (aim["prior_frame"],aim["prior_sha256"])!=(old["front_path"],old["front_sha256"]):
                raise ValueError("A prior camera hint was replaced")
            with np.load(frame,allow_pickle=False) as f:
                uv,point=sensor_reprojected_click(f["camera_in_base"],aim["actual_base"],old)
                try:
                    estimate=depth_cue(f["depth_m"],f["camera_in_base"],float(f["fov"]),uv)
                except ValueError:
                    estimate=None
                if (uv!=aim["projected_pixel"] or not np.allclose(point,aim["local_point"],rtol=0.,atol=1e-9) or
                        (estimate is not None and math.dist(estimate,point)<=.045)):
                    raise ValueError("Previous view used without validating the live camera rejection")
        park_ok=original["full_parked_task"]
        if park_ok and (not post or not post["passed"] or not first or
                        (r["role"]=="scheduled" and not executed)):
            raise ValueError("The stationary harvest bypassed the optical or scheduling evidence")
        # The conditional-head verifier accepts this receipt; its mobile outcome remains false.
        code=f"r{r['round']:02d}_{r['role']}"
        tmp=out/f"{code}_parked_receipt.json"
        save(tmp,dict(inputs=signed|r["inputs"],runs=[dict(view=original,status="tested",outcome="stationary_only",
                         mobile=dict(full_task=False,error=original.get("error")))]))
        term=out/f"{code}_terminal.json"
        terminal_audit(branch,tmp,term)
        measured=read(term)
        if park_ok and not any(a["decision"]["valid"] for a in measured["attempts"]):
            raise ValueError("No valid actual conditioned terminal observations supported the registered grasp")
        signed |= measured["inputs"]|fingerprints([tmp,term])
        rows.append(common|dict(mission=True,schedule=schedule,chosen=executed,target_reacquired=original["acquired"],
             aim_used=aim is not None,head_calls=len(measured["attempts"]),evidence=original,
             anchors=anchor,final_visual_recheck=post,second_budget=unique(events,"orchard_second_view_budget")))
    stats={mode:dict(attempted=sum(r["role"]==mode and r["started"] for r in rows),
                    reacquired=sum(r["role"]==mode and r.get("target_reacquired") is True for r in rows),
                    full_parked=sum(r["role"]==mode and r.get("evidence",{}).get("full_parked_task") is True for r in rows))
           for mode in ROLES}
    save(out/"verified.json",dict(inputs=signed,rows=rows,counts=stats,scope=cfg["scope"]))
    print(json.dumps(stats),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--output",type=lambda s:Path(s).resolve(),required=True)
    a=p.parse_args()
    run(a.root,a.output)
