"""Audit the fixed ranking cohorts and replay both decisions on each measured bank."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import math
from pathlib import Path

import numpy as np

from . import orchard_schedule_evidence as timing_core
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_clearance_policy_pair import MODES, SCHEMA, SCHEDULE
from .orchard_factorized_evidence import joined, planning, stages, timing, verify_role
from .orchard_factorized_schedule import choice


def score_bank(events, config, method, evidence):
    from .terminal_view_online import load, output_scores

    source=unique(events,"online_terminal_forecast_choice")
    if source is None:
        return None,[],None
    bank=[q for q in source["measurements"] if q.get("complete") and "learned_score" in q]
    frozen=config["checkpoints"]
    if len(bank)<2 or source["source_model"]!=(frozen if method=="learned" else {}):
        raise ValueError("Live ranking did not use the declared scorer or feasible candidate set")
    require_hashes(frozen|source["early_frames"])
    evidence.update(frozen|source["early_frames"])
    fits,width=load(frozen)
    methods=dict(learned=np.mean([output_scores(net,bank,width) for net in fits],axis=0),
                 projected=np.asarray([q["geometric_hint"] for q in bank]))
    original=np.asarray([q["learned_score"] for q in bank])
    if not all(np.isfinite(x).all() for x in methods.values()) or not np.allclose(original,methods[method],rtol=0.,atol=1e-7):
        raise ValueError("Frozen action scores did not reproduce")
    scores={key:{q["index"]:float(s) for q,s in zip(bank,vals,strict=True)} for key,vals in methods.items()}
    if any(len(c)!=len(bank) for c in scores.values()):
        raise ValueError("Duplicate action index in a measured shortlist")
    winners={key:max(values,key=lambda i:(values[i],-i)) for key,values in scores.items()}
    if winners[method]!=source["choice"]:
        raise ValueError("Registered live scorer did not choose its original top direction")
    return source,bank,dict(top=winners,scores=scores)


def replay(ranking,schedule):
    if ranking is not None and schedule is not None:
        alt={}
        for method, scores in ranking["scores"].items():
            rows=[t|dict(score=scores[t["index"]]) for t in schedule["forecasts"]]
            result=choice(rows,SCHEDULE)
            alt[method]={k:result[k] for k in ("index","kind","score","remaining_s")} if result else None
        return alt
    return None


def unavailable_settle_measurements(document):
    for row in document["runs"]:
        timeout=row.get("view",{}).get("settle_timeout")
        if not timeout:
            continue
        missing=[k for k in ("base_speed","base_yaw_rate") if timeout[k] is not None and not math.isfinite(timeout[k])]
        if missing:
            if row["outcome"]!="startup_or_ingress" or row["mobile"]["full_task"]:
                raise ValueError("Nonfinite telemetry cannot be accepted as a completed or parked trial")
            # The two original nonfinite measurements remain in the immutable harvest trace.
            row["view"]["settle_timeout"]=timeout|dict.fromkeys(missing,None)|dict(unavailable=missing)
    return document


@contextmanager
def native_summary():
    from . import orchard_prospective_trials as native

    raw=native.save
    native.save=lambda path,doc:raw(path,unavailable_settle_measurements(doc))
    try:
        yield native.audit
    finally:
        native.save=raw


def run(root,out):
    import torch
    from .orchard_terminal_live_trial import audit as terminal

    protocol=root/"protocol.json"
    d=read(protocol)
    require_hashes(d["inputs"])
    if d["schema"]!=SCHEMA:
        raise ValueError("Use the frozen clearance-qualified pairs")
    torch.set_num_threads(2)
    out.mkdir(parents=True,exist_ok=False)
    signed=d["inputs"]|fingerprints([protocol,Path(__file__)])
    rows=[]
    for job in d["runs"]:
        require_hashes(job["inputs"])
        branch=Path(job["branch"])
        cfg=read(branch/"comparison.json")
        method=job["method"]
        if cfg["ranking_method"]!=method or cfg["factor_role"]!=SCHEDULE:
            raise ValueError("Branch does not belong to this scorer and scheduler")
        label=f"{job['tree']}_{method}"
        raw=out/f"{label}_native.json"
        with native_summary() as native:
            native(branch,raw)
        doc=read(raw)
        signed |= doc["inputs"]|fingerprints([raw])
        row,=doc["runs"]
        summary={k:job[k] for k in ("layout","tree","site","park","method")}
        if row["status"]=="not_run":
            rows.append(summary|dict(status="not_run",full_task=False))
            continue
        run_dir=Path(row["view"]["directory"])
        harvest=run_dir/"harvest.json"
        schedule=performed=ranking=overhead=second=None
        clocks,budgets=[],[]
        if harvest.is_file():
            witness=out/f"{label}_terminal.json"
            terminal(branch,raw,witness)
            signed |= read(witness)["inputs"]|fingerprints([harvest,witness])
            events=read(harvest)["events"]
            source,bank,ranking=score_bank(events,cfg,method,signed)
            with verify_role(SCHEDULE):
                schedule,performed=timing_core.scheduled_evidence(events,source,bank)
            overhead=planning(events,schedule,SCHEDULE)
            clocks=joined(events,signed)
            second,budgets=timing(events,schedule,clocks)
        stamps=[c["image_ns"] for c in clocks if c["accepted"]]
        complete=row["mobile"]["full_task"]
        if (performed and stamps!=performed["anchor_stamps_ns"] or complete and (not performed or len(stamps)!=2)):
            raise ValueError("A completed run did not use the accepted physical exposure sequence")
        err=row["mobile"].get("error")
        if not harvest.is_file():
            bootstrap=run_dir/"bootstrap.log"
            if bootstrap.is_file():
                signed |= fingerprints([bootstrap])
                err=next((s for s in reversed(bootstrap.read_text().splitlines())
                          if s.startswith(("RuntimeError:","TimeoutError:"))),None)
        marks=(stages(row,schedule,clocks) if harvest.is_file() else
               dict.fromkeys(("park","target","planned","selected","two_exposures","bilateral","deposited","full_task"),False))
        rows.append(summary|dict(status=row["outcome"],error=err,full_task=complete,stages=marks,
             run=str(run_dir),original=str(raw),ranking=ranking,common_state_counterfactual=replay(ranking,schedule),
             schedule=schedule,executed=performed,planning=overhead,clocks=clocks,budget=second,contact_budgets=budgets))
    methods={}
    for mode in MODES:
        subset=[r for r in rows if r["method"]==mode]
        observed=[r for r in subset if r["status"]!="not_run"]
        methods[mode]=dict(enrolled=len(subset),observed=len(observed),outcomes=Counter(r["status"] for r in subset),
             phases=Counter(k for r in observed for k,v in r["stages"].items() if v))
    pairs=[]
    for tree in sorted({r["tree"] for r in rows}):
        part={r["method"]:r for r in rows if r["tree"]==tree}
        if set(part)!=set(MODES):
            raise ValueError("Lost one of the frozen paired branches")
        pairs.append(dict(tree=tree,both_measured=all(r["status"]!="not_run" for r in part.values()),
              both_reached_scheduler=all(r.get("schedule") is not None for r in part.values()),
              completed={k:r["full_task"] for k,r in part.items()}))
    save(out/"verified.json",dict(inputs=signed,registration=d["registration"],rows=rows,methods=methods,pairs=pairs,
         scope="Native paired execution with all admission vetoes plus same-state ranking replay. "
               "Each tree, not every frame or repeated policy, is one independent unit."))
    print(json.dumps(dict(methods=methods,pairs=pairs)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    run(a.root,a.output)
