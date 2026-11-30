"""Reconstruct the phase-veto and paired view endpoints from registered raw evidence."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_oblique_views import MENU, SCHEMA, VOTE_MARGIN, destinations
from .orchard_phase_gate import trigger
from .orchard_phase_probe import agree, MAX_SIM_NS, MAX_WALL_NS, MIN_SPACING_NS
from .orchard_pregrasp_scores import extract, native_output
from .stem_match_plan import comparable, pose_gap


MEASURED = ("stay", "retreat")


def verify_scores(f, record):
    v = native_output(record["scores"], VOTE_MARGIN)
    if (any(record[k]!=val for k,val in v.items()) or
            int(f["depth_ns"])!=record["wrist_ns"] or int(f["overview_ns"])!=record["overview_ns"] or
            list(f["tcp_in_base"])!=record["tcp"]):
        raise ValueError("Approved decision is not the original score vector at the measured exposure")


def paired_stats(rows):
    fired = [r for r in rows if r["trigger"]]
    # Missing observations are not classifier mistakes. Both baselines must be measured
    # for a new option to be called a rescue of their observed failure.
    common = [r for r in fired if all(a in r["outcomes"] for a in MEASURED)]
    baseline_failed = [r for r in common if not any(r["outcomes"][a] for a in MEASURED)]
    expanded = [r for r in baseline_failed if any(r["outcomes"].get(a) for a in MENU[2:])]
    full = [r for r in common if len(r["outcomes"])==len(MENU)]
    contrast = {}
    for side in ("minus","plus"):
        a,b = "oblique_"+side,"aimed_"+side
        same = [r["outcomes"] for r in fired if all(k in r["outcomes"] for k in (a,b))]
        contrast[side] = dict(paired=len(same), aim_only=sum(y[b] and not y[a] for y in same),
                              fixed_only=sum(y[a] and not y[b] for y in same),
                              both_yes=sum(y[a] and y[b] for y in same))
    return dict(first_observed=sum("first" in r for r in rows),triggered=len(fired),
                both_baselines_measured=len(common), full_menu_measured=len(full),
                baseline_pass=sum(any(r["outcomes"][a] for a in MEASURED) for r in common),
                baseline_pass_full=sum(any(r["outcomes"][a] for a in MEASURED) for r in full),
                expanded_pass_full=sum(any(r["outcomes"].values()) for r in full),
                expanded_only=len(expanded), expanded_only_trees=sorted({r["tree"] for r in expanded}),
                expanded_only_contexts=[(r["tree"],r["context"]["index"]) for r in expanded],
                per_option={a:dict(measured=sum(a in r["outcomes"] for r in fired),
                                   accepted=sum(bool(r["outcomes"].get(a)) for r in fired),
                                   status=Counter(r["choice_status"].get(a,"not_attempted") for r in fired))
                            for a in MENU}, same_translation=contrast)


def check_context(path, job, trace, signed):
    row = read(path)
    c = row["context"]
    if c not in job["contexts"] or list(row["choices"])!=c["order"][:len(row["choices"])]:
        raise ValueError("Pose or counterbalanced acquisition order changed")
    expected = destinations(np.asarray(row["origin"],dtype=float))
    result = dict(tree=job["tree"],site=job["site"],fold=job["fold"],layout=job["layout"],
                  context=c,status=row["status"],trigger=None,outcomes={},choice_status={},options={},
                  record=str(path), error=row.get("error"))
    if "first" not in row:
        if row["choices"] or row["status"]!="context_veto":
            raise ValueError("Observation action preceded its genuine phase trigger")
        return result
    start = extract(row["initial"],row["origin"],row,signed)
    first = row["first"]
    verify_scores(start,first)
    why = trigger(first["action"],first["margin"])
    if why!=row["trigger"] or (not why and row["choices"]):
        raise ValueError("The phase gate changed or bypassed its original veto")
    result |= dict(initial=row["initial"],first=first,trigger=why)
    previous = first["wrist_ns"]
    prior_wrist, prior_overview = first["wrist_ns"],first["overview_ns"]
    for name,r in row["choices"].items():
        if pose_gap(r["goal"],expected[name])[0]>1e-9 or pose_gap(r["goal"],expected[name])[1]>1e-9:
            raise ValueError("The measured contrast no longer matches the same-translation design")
        result["choice_status"][name] = r["status"]
        if r["eligible"]!=(r["status"]=="measured"):
            raise ValueError("A veto was counted as available")
        if not r["eligible"]:
            for raw in r.get("views",[]):
                extract(raw,r["goal"],row,signed)
            if "returned_frame" in r:
                extract(r["returned_frame"],row["origin"],row,signed)
            continue
        t0,t1 = r["begin_ns"],r["end_ns"]
        if (not previous<=t0<t1<=t0+MAX_SIM_NS or not 0<r["wall_ns"]<=MAX_WALL_NS or
                not comparable(r["return_tcp"],row["body"],row["origin"],row["body"])):
            raise ValueError("The round trip breached its timing or restored pose")
        starts = [e for e in trace if e["event"]=="motion_execution_started" and
                  t0<=round(1e9*e["sim_time"])<=t1]
        ends = [e for e in trace if e["event"]=="motion_execution_completed" and
                t0<=round(1e9*e["sim_time"])<=t1]
        if not len(starts)==len(ends)==(0 if name=="stay" else 2):
            raise ValueError("Checked return did not correspond to measured arm execution")
        if name!="stay" and (len(r["planned_legs"])!=2 or
                not comparable(r["actual_out_tcp"],row["body"],r["goal"],row["body"])):
            raise ValueError("A transformed observation did not move to its signed destination")
        for q,v in zip(r["views"],r["votes"],strict=True):
            f = extract(q,r["goal"],row,signed)
            verify_scores(f,v)
        a,b = r["votes"]
        extract(r["returned_frame"],row["origin"],row,signed)
        return_stamp, return_overview = r["returned_frame"]["matched_ns"]
        if (not t0<a["wrist_ns"]<b["wrist_ns"]<return_stamp<=t1 or
                min(a["wrist_ns"]-prior_wrist,a["overview_ns"]-prior_overview,
                    b["wrist_ns"]-a["wrist_ns"],b["overview_ns"]-a["overview_ns"],
                    return_stamp-b["wrist_ns"])<MIN_SPACING_NS or
                return_overview-b["overview_ns"]<MIN_SPACING_NS or
                (name!="stay" and not (ends[0]["sim_time"]-0.1<=a["wrist_ns"]*1e-9 and
                 b["wrist_ns"]*1e-9<=starts[1]["sim_time"]+0.1))):
            raise ValueError("One of the repeated frames is stale or outside the observation leg")
        accepted = agree(r["votes"], VOTE_MARGIN)
        if accepted!=r["voted_advance"]:
            raise ValueError("Stored approval disagrees with two actual native decisions")
        result["outcomes"][name] = accepted
        duration = (t1-t0)*1e-9
        return_error = pose_gap(r["return_tcp"],row["origin"])[0]
        result["options"][name] = dict(accepted=accepted,seconds=duration,planned_s=r["reserved_s"],
                                      return_error_m=return_error,votes=r["votes"],views=r["views"],
                                      returned=r["returned_frame"])
        previous = t1
        prior_wrist, prior_overview = return_stamp, return_overview
    return result


def audit(root, output, selection=None):
    lock = root/"protocol.json"
    cfg = read(lock)
    if cfg["schema"]!=SCHEMA or list(MENU)!=cfg["menu"] or cfg["vote_margin"]!=VOTE_MARGIN:
        raise ValueError("Use a frozen physical view bank with the original VLA margin")
    signed = cfg["inputs"]|fingerprints([lock,Path(__file__)])
    require_hashes(signed)
    rows, jobs = [], []
    for job in cfg["jobs"]:
        if selection and job["fold"]!=selection:
            continue
        ident = job["id"]
        receipt = root/"attempts"/(ident+".json")
        out = root/ident
        r = read(receipt)
        require_hashes(r["inputs"])
        signed |= r["inputs"]|fingerprints([receipt])
        if r["job"]!=job:
            raise ValueError("The attempted tree did not match the pre-registered location")
        harvest, report, failure = out/"harvest.json", out/"summary.json", None
        if harvest.is_file():
            doc = read(harvest)
            mission = read(out/"scene/rdk/mission.json")
            if (mission["can_required_for_motion"] or mission["hpm6750_enabled"] or
                    mission["paper_target_site"]!=job["site"] or doc["harvested"] or
                    any(e["event"] in ("stem_detached_from_tree","stem_contacts_confirmed","task_action_executed")
                        for e in doc["events"])):
                raise ValueError("Observation capture changed the target or performed a grasp")
            found = set()
            for p in map(Path,r["records"]):
                if p.parents[1]!=out or p.name!="record.json":
                    raise ValueError("The raw context does not belong to the registered world")
                a = check_context(p,job,doc["events"],signed)
                idx = a["context"]["index"]
                if idx in found:
                    raise ValueError("Duplicated context in the attempt ledger")
                found.add(idx)
                rows.append(a)
            failure = next((e["error"] for e in reversed(doc["events"]) if e["event"]=="oblique_view_failed"),None)
        if report.is_file():
            m = read(report)
            if (m["native"]["adapter_sha256"]!=cfg["inputs"][cfg["adapter"]] or
                    m["native"]["min_margin"]!=VOTE_MARGIN or m["harvest_executed"] or m["physical_can"]):
                raise ValueError("Observation bank signature differs from the original native model")
        jobs.append(job|dict(exit_code=r["exit_code"],failure=failure,counts=r["counts"]))
    stats = {}
    for fold in {j["fold"] for j in jobs}:
        world = [j for j in jobs if j["fold"]==fold]
        stats[fold] = paired_stats([r for r in rows if r["fold"]==fold]) | dict(
            enrolled_trees=len(world),enrolled_contexts=sum(len(j["contexts"]) for j in world))
    value = dict(schema="checked-oblique-view-evidence-v1",config=str(lock),inputs=signed,jobs=jobs,
                 rows=rows,stats=stats,scope="Observational opportunity, not runtime menu trials or grasp success.")
    save(output,value)
    print(json.dumps(stats),flush=True)
    return value


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=lambda s:Path(s).resolve())
    p.add_argument("--output",required=True,type=lambda s:Path(s).resolve())
    p.add_argument("--fold",choices=("diagnostic","train","calibration","transfer"))
    a = p.parse_args()
    audit(a.root,a.output,a.fold)
