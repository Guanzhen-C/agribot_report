"""Audit per-stratum, native held-out transfer, including all censored stages."""

import argparse
from collections import Counter,defaultdict
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import torch

from .approach_capture import fingerprints,require_hashes
from .catalog import file_hash
from .heldout_results import unique
from .joint_stations import read,save
from .live_mechanical_audit import audit_one
from .mobile_harvest_trials import checked
from .stem_transport_fit import get_terminal
from .stem_view_result import audit as audit_motion


def material_check(directory,registered,code,sources):
    output=directory/"scene"
    manifest=output/"transfer_condition.json"
    if not manifest.is_file():
        if code==0:
            raise ValueError("Successful transfer lacks the registered scene condition")
        return None
    actual=read(manifest)
    require_hashes(actual["inputs"])
    if (actual["tree"]!=registered["tree"] or
            any(actual[k]!=v for k,v in registered["condition"].items()) or
            actual["running_world_sha256"]!=file_hash(output/"world.sdf")):
        raise ValueError("Physical simulator was not run with the same locked conditions")
    w=ET.parse(output/"world.sdf").find("world")
    if actual["light"]=="side_overcast":
        sun=w.find("light[@name='sun'][@type='directional']")
        if sun.findtext("direction")!="0.62 -0.28 -0.72" or w.findtext("scene/ambient")!="0.65 0.69 0.75 1":
            raise ValueError("Recorded side-light XML does not contain its declared physical lighting")
    if actual["light"]=="native_daylight" and actual["running_world_sha256"]!=actual["native_pre_light_sha256"]:
        raise ValueError("Native declared condition was changed")
    sources.update(fingerprints([manifest,output/"world.sdf"]))
    return actual


def first_failure(mobile,view,certificate):
    if mobile["full_task"]:
        return "complete_loaded_departure"
    if mobile.get("ingress") is None:
        return "startup_or_ingress"
    if not view["acquired"]:
        return "wrist_or_correct_target"
    if not certificate or not certificate["complete"]:
        return "native_approach_guard"
    if not all(view["bilateral_pad_matches"]):
        return "optics_or_vla_before_bilateral"
    if not view["deposited"]:
        return "detach_or_deposit"
    return "egress_or_payload_retention"


def summarize(rows,registry):
    table={}
    grouped=defaultdict(list)
    for row in rows:
        grouped[row["stratum"]].append(row)
    for strata in sorted(set(r["stratum"] for r in registry)):
        part=[r for r in registry if r["stratum"]==strata]
        n=len(part)
        prepared=[r for r in part if r["status"]=="scheduled"]
        tally=dict(registered=n,scheduled=len(prepared),admission=Counter(r["status"] for r in part))
        for mode in ("shortest","mechanical_q"):
            a=[r for r in grouped[strata] if r["mode"]==mode]
            if [r["tree"] for r in a]!=[r["tree"] for r in prepared]:
                raise ValueError("The declared paired denominator cannot be reduced to successful runs")
            tally[mode]=dict(complete=sum(r["mobile"]["full_task"] for r in a),
                      confirmed=sum(r["view"]["acquired"] for r in a),
                      reached_park=sum(r["mobile"].get("ingress") is not None for r in a),
                      measured_failure_stage=Counter(r["first_outcome"] for r in a))
        table[strata]=tally
    return table


def run(root,output):
    torch.set_num_threads(2)
    cfg=checked(root)
    cohort=root/"cohort.json"
    group=read(cohort)
    require_hashes(group["inputs"])
    files=fingerprints([root/"trial.json",cohort,Path(__file__)])
    index={r["tree"]:r for r in group["rows"]}
    rows=[]
    for pair in cfg["trials"]:
        lookup=index[pair["tree"]]
        if lookup["status"]!="scheduled" or lookup["site"]!=pair["site"]:
            raise ValueError("Trial differs from the frozen target")
        base=read(Path(read(Path(pair["guard"]))["centering"]))
        fit=read(Path(base["fit"]))
        require_hashes(fit["plan"])
        models=get_terminal(Path(fit["late"]))
        for mode in pair["order"]:
            record=audit_one(root,pair["tree"],mode,pair["archive"],files)
            directory=Path(record["directory"])
            status=audit_motion(directory,record["process_exit"],pair["site"],models,files)
            label=material_check(directory,lookup,record["process_exit"],files)
            stage=None
            if (directory/"harvest.json").is_file():
                events=read(directory/"harvest.json")["events"]
                stage=unique(events,"mobile_station_certificate_recheck")
                synchronized=[e for e in events if e["event"]=="native_optical_joint_sync" and e["accepted"]]
                if status["full_task"] and (not stage or not stage["complete"] or not synchronized):
                    raise ValueError("Completion requires a verified live approach and native synchronized optics")
            if (directory/"mission.json").is_file():
                observed=read(directory/"mission.json").get("initial_observed_base")
                if observed and math.dist(observed[:2],lookup["perturbed_start"][:2])>.15:
                    raise ValueError("Did not start within the registered transfer spawn envelope")
            row=dict(tree=pair["tree"],site=pair["site"],stratum=lookup["stratum"],mode=mode,view=record,
                     mobile=status,certificate=stage,condition=label,first_outcome=first_failure(status,record,stage))
            rows.append(row)
    scores=summarize(rows,group["rows"])
    save(output,dict(inputs=files,results=rows,registered=group["rows"],scores=scores,
         scope="Prospective disjoint-tree transfer on the same orchard assets, not cross-orchard field evidence."))
    print(json.dumps(scores),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","output"):
        p.add_argument("--"+n,type=lambda s:Path(s).resolve(),required=True)
    a=p.parse_args()
    run(a.root,a.output)


if __name__=="__main__":
    main()
