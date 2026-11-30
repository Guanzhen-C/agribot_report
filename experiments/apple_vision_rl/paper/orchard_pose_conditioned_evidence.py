"""Audit pre-action RGB-D, actual arm legs and exact canonical handoffs."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_oblique_evidence import paired_stats, verify_scores
from .orchard_oblique_views import destinations
from .orchard_phase_gate import trigger, VOTE_MARGIN
from .orchard_phase_probe import agree, MAX_SIM_NS, MAX_WALL_NS, MIN_SPACING_NS
from .orchard_pose_conditioned_capture import CANONICAL_M, MENU, SCHEMA, origin_at
from .orchard_pregrasp_scores import extract
from .stem_match_plan import comparable, pose_gap


VERIFIED = "orchard-measured-park-phase-view-evidence-v1"
FOLDS = ("train","calibration","test")


def events_between(trace, kind, low, high):
    return [e for e in trace if e["event"]==kind and low<=round(1e9*e["sim_time"])<=high]


def measured_choice(name, reply, row, trace, signed, last):
    canonical, origin, body = (row[k] for k in ("canonical","origin","body"))
    target = reply["goal"]
    begin, end = reply["begin_ns"], reply["end_ns"]
    via = name!="stay"
    returning = via or row["context"]["advance_m"]>0
    if (not last[0]<begin<end<=begin+MAX_SIM_NS or not 0<reply["wall_ns"]<=MAX_WALL_NS or
            not comparable(reply["actual_out_tcp"],body,target,body) or
            not comparable(reply["return_tcp"],body,canonical,body) or
            pose_gap(reply["return_tcp"],canonical)[0]>CANONICAL_M):
        raise ValueError("Checked view does not have a timely measured return to canonical staging")
    starts, ends = (events_between(trace,"motion_execution_"+kind,begin,end) for kind in ("started","completed"))
    if not len(starts)==len(ends)==len(reply["planned_legs"])==int(via)+int(returning):
        raise ValueError("Claimed view/return does not match executed arm-controller legs")
    votes = reply["votes"]
    if len(votes)!=2:
        raise ValueError("Two original decisions are required")
    for raw,vote in zip(reply["views"],votes,strict=True):
        verify_scores(extract(raw,target,row,signed),vote)
    returned = extract(reply["returned_frame"],canonical,row,signed)
    if pose_gap(returned["tcp_in_base"],canonical)[0]>CANONICAL_M:
        raise ValueError("Signed canonical wrist frame is outside handoff tolerance")
    stm = [(v["wrist_ns"],v["overview_ns"]) for v in votes]+[tuple(reply["returned_frame"]["matched_ns"])]
    if (not begin<stm[0][0]<stm[1][0]<stm[2][0]<=end or
            any(min(b[0]-a[0],b[1]-a[1])<MIN_SPACING_NS for a,b in zip([last,*stm[:-1]],stm)) or
            (via and stm[0][0]<round(1e9*ends[0]["sim_time"])) or
            (returning and not stm[1][0]<=round(1e9*starts[-1]["sim_time"])<=
             round(1e9*ends[-1]["sim_time"])<=stm[2][0])):
        raise ValueError("View frames are stale or not from the executed observation interval")
    approved = agree(votes,VOTE_MARGIN)
    if approved!=reply["voted_advance"]:
        raise ValueError("Approval cannot be reconstructed from the original two native decisions")
    return dict(accepted=approved,seconds=(end-begin)*1e-9,planned_s=reply["reserved_s"],
                return_error_m=pose_gap(reply["return_tcp"],canonical)[0],
                votes=votes,views=reply["views"],returned=reply["returned_frame"]),stm[-1]


def context(raw,job,trace,signed):
    row = read(raw)
    c = row["context"]
    shifted = c["advance_m"]>0
    if (c not in job["contexts"] or list(row["choices"])!=c["order"][:len(row["choices"])] or
            max(pose_gap(row["origin"],origin_at(np.array(row["canonical"]),c["advance_m"])))>1e-9):
        raise ValueError("Observed tree intervention differs from the pre-registered order and geometry")
    result = {k:job[k] for k in ("tree","site","fold","layout")} | dict(
             context=c,status=row["status"],error=row.get("error"),record=str(raw),
             trigger=None,outcomes={},options={},choice_status={})
    if "first" not in row:
        if row["choices"] or row["status"]!="context_veto":
            raise ValueError("Read an intervention before its original phase trigger")
        return result
    start = extract(row["initial"],row["origin"],row,signed)
    verify_scores(start,row["first"])
    origin,body = row["origin"],row["body"]
    if not comparable(row["at_challenge"],body,origin,body):
        raise ValueError("No actual checked measurement at the registered intervention")
    before = row["first"]["wrist_ns"]
    prefix = [e for e in trace if e["event"]=="pose_conditioned_context" and e["index"]==c["index"]-1]
    after = round(1e9*prefix[-1]["sim_time"]) if prefix else 0
    if shifted and not events_between(trace,"motion_execution_completed",after,before):
        raise ValueError("The shifted observation does not follow an executed approach")
    why = trigger(row["first"]["action"],row["first"]["margin"])
    if row["trigger"]!=why or (not why and row["choices"]):
        raise ValueError("No physical view action is allowed to bypass the frozen phase gate")
    last = tuple(row["initial"]["matched_ns"])
    result |= dict(trigger=why,first=row["first"],initial=row["initial"])
    expected = destinations(np.array(origin))
    for name, reply in row["choices"].items():
        if max(pose_gap(reply["goal"],expected[name]))>1e-9:
            raise ValueError("The physical paired camera contrast has changed")
        result["choice_status"][name] = reply["status"]
        if reply["eligible"]!=(reply["status"]=="measured"):
            raise ValueError("A planner or sensor veto was counted as a completed observation")
        if not reply["eligible"]:
            for frame in reply.get("views",[]):
                extract(frame,reply["goal"],row,signed)
            if "returned_frame" in reply:
                extract(reply["returned_frame"],row["canonical"],row,signed)
            continue
        observed,last = measured_choice(name,reply,row,trace,signed,last)
        result["outcomes"][name] = observed["accepted"]
        result["options"][name] = observed
    return result


def audit(root, output):
    lock = root/"protocol.json"
    cfg = read(lock)
    if (cfg["schema"],tuple(cfg["menu"]),cfg["vote_margin"])!=(SCHEMA,MENU,VOTE_MARGIN):
        raise ValueError("Input is not the frozen six-action native acquisition")
    signed = cfg["inputs"]|fingerprints([lock,Path(__file__)])
    require_hashes(signed)
    jobs, rows = [], []
    for job in cfg["jobs"]:
        ident = job["id"]
        attempt = root/"attempts"/(ident+".json")
        receipt = read(attempt)
        require_hashes(receipt["inputs"])
        signed |= receipt["inputs"]|fingerprints([attempt])
        stage = root/ident
        if receipt["job"]!=job:
            raise ValueError("An attempted tree or split does not belong to the locked cohort")
        failure = None
        if (stage/"summary.json").is_file():
            meta = read(stage/"summary.json")
            if (meta["native"]["adapter_sha256"]!=cfg["inputs"][cfg["adapter"]] or
                    meta["native"]["min_margin"]!=VOTE_MARGIN or meta["physical_can"] or meta["harvest_executed"]):
                raise ValueError("Original action model or stationary software-only boundary changed")
        if (stage/"harvest.json").is_file():
            doc = read(stage/"harvest.json")
            mission = read(stage/"scene/rdk/mission.json")
            forbidden = {"stem_detached_from_tree","stem_contacts_confirmed","task_action_executed"}
            if (mission["can_required_for_motion"] or mission["hpm6750_enabled"] or
                    mission["paper_target_site"]!=job["site"] or doc["harvested"] or
                    any(e["event"] in forbidden for e in doc["events"])):
                raise ValueError("Capture changed target or performed a grasp")
            found = set()
            this = []
            for raw in map(Path,receipt["records"]):
                if raw.parents[1]!=stage or raw.name!="record.json":
                    raise ValueError("A raw observation file belongs to a different experiment")
                try:
                    r = context(raw,job,doc["events"],signed)
                except (ValueError,KeyError) as error:
                    raise ValueError(f"{raw}: {error}") from error
                i = r["context"]["index"]
                if i in found:
                    raise ValueError("Duplicated registered context")
                found.add(i)
                this.append(r)
            if Counter(r["status"] for r in this)!=receipt["counts"]:
                raise ValueError("Attempt record disagrees with measured and nonmeasured contexts")
            rows.extend(this)
            failure = next((e["error"] for e in reversed(doc["events"]) if e["event"]=="oblique_view_failed"),None)
        jobs.append(job|dict(exit_code=receipt["exit_code"],failure=failure))
    stats = {}
    for fold in FOLDS:
        roster = [j for j in jobs if j["fold"]==fold]
        part = [r for r in rows if r["fold"]==fold]
        stats[fold] = paired_stats(part)|dict(enrolled_trees=len(roster),
           enrolled_contexts=sum(len(j["contexts"]) for j in roster),recorded_contexts=len(part),
           positive_trees=sorted({r["tree"] for r in part if any(r["outcomes"].values())}),
           triggered_trees=sorted({r["tree"] for r in part if r["trigger"]}),
           by_offset={str(x):paired_stats([r for r in part if r["context"]["advance_m"]==x])
                      for x in cfg["offsets_m"]})
    save(output,dict(schema=VERIFIED,config=str(lock),inputs=signed,jobs=jobs,rows=rows,stats=stats,
         scope="Stationary, original VLA phase votes, physical check and return; neither grasp nor mobile success."))
    print(json.dumps({k:{n:v for n,v in s.items() if n!="by_offset"} for k,s in stats.items()}),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    audit(a.root,a.output)
