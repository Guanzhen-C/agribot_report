"""Verify real pregrasp acquisitions and the unchanged VLA action margin."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_clearance_pair_evidence import native_summary
from .orchard_factorized_evidence import joined, planning, timing, verify_role
from .orchard_phase_probe import MAX_SIM_NS, MIN_SPACING_NS, SCHEMA, agree
from .orchard_schedule_evidence import forecast_evidence, scheduled_evidence


def vote(entry, meta, events, signed):
    from task_vla_wire import Action, SCHEMA as NO_VISUAL, STATE_DIM, task_views, visual_feedback

    require_hashes(entry["files"])
    raw, encoded = (Path(entry[k]) for k in ("raw","encoded"))
    if set(entry["files"])!={str(raw),str(encoded)}:
        raise ValueError("The vote is missing its original camera frame and packed network input")
    signed |= entry["files"]
    proof,=[e for e in events if e["event"]=="native_optical_joint_sync" and e["frame"]==str(raw) and e["accepted"]]
    if proof["depth_stamp_ns"]!=entry["wrist_ns"]:
        raise ValueError("The native camera and joint feedback receipt is not for the voted image")
    with np.load(raw,allow_pickle=False) as image,np.load(encoded,allow_pickle=False) as vla:
        if (int(image["depth_stamp_ns"])!=entry["wrist_ns"] or int(image["overview_stamp_ns"])!=entry["overview_ns"] or
                image["tcp_in_base"].tolist()!=entry["tcp"] or image["base_in_world"].tolist()!=entry["body"]):
            raise ValueError("The vote does not match its recorded optical and pose evidence")
        views=task_views(image["wrist_rgb"],image["wrist_depth_m"],image["overview_rgb"])
        if meta["view_schema"]!=NO_VISUAL:
            views,_=visual_feedback(views,np.zeros(STATE_DIM,dtype=np.float32))
        if not np.array_equal(views,vla["views"]) or not np.isfinite(vla["state"]).all():
            raise ValueError("The packed policy input is not the recorded wrist/overview acquisition")
    scores=np.asarray(entry["scores"],dtype=np.float32)
    if scores.shape!=(len(Action),) or not np.isfinite(scores).all():
        raise ValueError("Invalid original native VLA scores")
    lo,hi=np.argsort(scores)[-2:]
    expected=float(scores[hi]-scores[lo])
    if expected!=entry["margin"] or entry["action"]!=Action(int(hi)).name or entry["accepted"]!=(expected>=meta["min_margin"]):
        raise ValueError("The original VLA output or margin was replaced")
    clock=entry.get("clock")
    if clock and (clock["image_ns"]!=entry["wrist_ns"] or clock["accepted"] and clock["after_ns"]<entry["wrist_ns"]):
        raise ValueError("A probe cannot shift its measured exposure time")


def observation_receipts(mode, document, signed):
    items=document["events"]
    meta=document["vla"]
    original=[e for e in items if e["event"]=="orchard_pregrasp_vote" and e["label"]=="original"]
    extra=[e for e in items if e["event"]=="orchard_pregrasp_vote" and e["label"]=="probe"]
    move=[e for e in items if e["event"]=="orchard_pregrasp_probe_move"]
    decision=unique(items,"orchard_pregrasp_agreement")
    restore=unique(items,"orchard_pregrasp_resume")
    if len(original)>1 or len(extra)>2 or mode=="passive" and move:
        raise ValueError("Intervention or observation budget changed")
    if original:
        require_hashes({meta["adapter"]:meta["adapter_sha256"]})
        signed[meta["adapter"]]=meta["adapter_sha256"]
    for e in [*original,*extra]:
        if e["method"]!=mode:
            raise ValueError("Probe vote came from another registered treatment")
        vote(e,meta,items,signed)
    for previous,current in zip([*original,*extra],[*extra]):
        if any(current[k]-previous[k]<MIN_SPACING_NS for k in ("wrist_ns","overview_ns")):
            raise ValueError("A retry reuses old visual evidence")
        if not current["clock"]["accepted"] and decision:
            raise ValueError("Unmatched clock allowed an action")
    if decision and (not original or original[0]["accepted"] or decision["approved"]!=agree(extra,meta["min_margin"]) or
            (mode=="axial" and (not move or move[0]["phase"]!="retreat" or
             any(not .015<=math.dist(e["tcp"][:3],original[0]["tcp"][:3])<=.021 for e in extra)))):
        raise ValueError("Vote agreement bypassed the registered real motion or confidence requirements")
    if restore:
        allowed=unique(items,"task_policy_step",action="ADVANCE",accepted=True,guard_state="pregrasp")
        if (not decision or not decision["approved"] or not allowed or allowed["wrist_stamp_ns"]!=extra[-1]["wrist_ns"] or
                not 0<restore["verified_age_ns"]<=MAX_SIM_NS or restore["clock"]["image_ns"]!=restore["restored_ns"] or
                (mode=="axial" and not any(m["phase"]=="restore_for_advance" for m in move))):
            raise ValueError("The original VLA output and motion restoration did not agree")
        require_hashes(restore["inputs"])
        signed |= restore["inputs"]
        with np.load(restore["canonical_frame"],allow_pickle=False) as f:
            if (int(f["depth_stamp_ns"])!=restore["restored_ns"] or restore["restored_ns"]<=restore["vote_ns"] or
                    math.dist(f["tcp_in_base"][:3],original[0]["tcp"][:3])>.0015):
                raise ValueError("Restoration did not supply a new observation at the original checked pose")
    return dict(original=original,observations=extra,motion=move,decision=decision,resumed=restore)


def run(root,out):
    import torch
    from .orchard_terminal_live_trial import audit as optical

    lock=root/"protocol.json"
    cfg=read(lock)
    require_hashes(cfg["inputs"])
    if cfg["probe_schema"]!=SCHEMA:
        raise ValueError("This is not an observation retry study")
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=False)
    signed=cfg["inputs"]|fingerprints([lock,Path(__file__)])
    rows=[]
    for job in cfg["runs"]:
        require_hashes(job["inputs"])
        branch=Path(job["branch"])
        mode=job["case"]
        original=out/f"{mode}_native.json"
        with native_summary() as audit:
            audit(branch,original)
        n=read(original)
        signed |= n["inputs"]|fingerprints([original])
        result,=n["runs"]
        if result["status"]=="not_run":
            rows.append(dict(mode=mode,status="not_run"))
            continue
        run_dir=Path(result["view"]["directory"])
        raw=run_dir/"harvest.json"
        details=None
        action=performed=None
        if raw.is_file():
            receipt=out/f"{mode}_optical.json"
            optical(branch,original,receipt)
            signed |= read(receipt)["inputs"]|fingerprints([receipt,raw])
            doc=read(raw)
            details=observation_receipts(mode,doc,signed)
            events=doc["events"]
            source,bank=forecast_evidence(events,read(branch/"comparison.json"),signed)
            with verify_role("combined"):
                action,performed=scheduled_evidence(events,source,bank)
            planning(events,action,"combined")
            clocks=joined(events,signed)
            timing(events,action,clocks)
            if details["observations"] and action and not details["resumed"]:
                raise ValueError("The proposed pregrasp retry bypassed the true return and new exposure")
        if result["mobile"]["full_task"] and not performed:
            raise ValueError("Mechanical completion lacks the normal certified action")
        rows.append(dict(mode=mode,run=str(run_dir),status=result["outcome"],poses=details,schedule=action,
             ingress=result["mobile"].get("ingress"),full_task=result["mobile"]["full_task"],error=result["mobile"].get("error")))
    save(out/"verified.json",dict(inputs=signed,rows=rows,scope=cfg["scope"]))
    print(json.dumps([dict(mode=r["mode"],status=r["status"],error=r.get("error"),
          votes=[(e["action"],e["margin"]) for e in ((r.get("poses") or {}).get("observations") or [])]) for r in rows]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    run(a.root,a.output)
