"""Audit exact target recovery, timing, native bilateral contact, and loaded egress."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .fruit_target import BIND_RADIUS_M
from .heldout_results import measured_leg, native_pad_counts, unique
from .heldout_stem_replay import reference
from .joint_stations import read, save
from .stem_axis import jaw_intercept, stem_in_shell
from .stem_axis_benchmark import maps
from .stem_axis_mobile_result import chassis
from .stem_transport import persistent
from .stem_transport_data import input_only, rgbd
from .stem_transport_fit import get_terminal


def optical_record(h, axis, fit, files):
    common = unique(h,"paper_stem_temporal_anchors")["anchors"]
    anchors = {}
    for anchor in common+[p["anchor"] for p in h if p["event"]=="paper_stem_adaptive_view"]:
        if anchor is not None:
            old = anchors.setdefault(anchor["path"],anchor)
            if old!=anchor:
                raise ValueError("Repeated acquisition path has inconsistent estimate metadata")
    names = axis["before"].get("support_paths",[])
    if len(set(names))!=len(names) or not set(names).issubset(anchors):
        raise ValueError("The optical correction and stored camera hypotheses do not refer to the same frames")
    pair = [anchors[k] for k in names]
    for p in anchors.values():
        require_hashes({p["path"]:p["sha256"]})
        files[p["path"]] = p["sha256"]
        if rgbd(Path(p["path"]))["stamp"]!=p["stamp"]:
            raise ValueError("The archived source image and transported estimate have different timestamps")
    net,cutoff = fit
    results = {}
    for slot, field, checksum in (("pre","frame","frame_sha256"),("post","after_frame","after_sha256")):
        if field not in axis:
            continue
        path = Path(axis[field])
        require_hashes({str(path):axis[checksum]})
        files[str(path)] = axis[checksum]
        f = input_only(rgbd(path),None)
        prob, = maps(net,"depth_mask",[f],"cpu")
        if pair:
            results[slot] = persistent(pair,f|dict(prob=prob,cutoff=cutoff))
    return results


def audit(path, code, site, fit, inputs, case=None):
    mission_path,harvest_path = path/"mission.json",path/"harvest.json"
    files = [f for f in (mission_path,harvest_path,path/"nav_truth.jsonl",path/"base_contacts.jsonl",
                         path/"gazebo_harvest.mp4",path/"arm_commands.jsonl",path/"closing_feedback.jsonl") if f.is_file()]
    inputs.update(fingerprints(files))
    if not (mission_path.is_file() and harvest_path.is_file()):
        if code==0:
            raise ValueError("Missing original evidence for completed process")
        return dict(process_exit=code,full_task=False,status="no motion report")
    mission,h = read(mission_path),read(harvest_path)["events"]
    events = mission["events"]
    if mission["physical_can"]:
        raise ValueError("Accept only the registered isolated simulated orchard")
    bound = unique(h,"paper_visual_target_bound")
    model = None if bound is None else bound["model"]
    if bound is not None and (bound["site"]!=site or not 0.<=bound["measured_association_error_m"]<=BIND_RADIUS_M):
        raise ValueError("Trial changed the admitted fruit")
    checks = [e for e in h if e["event"]=="chain_candidate_verified" and e["labels"]==[1]*4]
    angle = [c["angle"] for c in checks]
    if case is not None and any(a!=case["angle"] for a in angle):
        raise ValueError("The asserted matched angle was changed")
    entry = measured_leg(events,"mobile_to_pickup",mission["initial_observed_base"]) if mission.get("initial_observed_base") else None
    exit_ = measured_leg(events,"mobile_with_cargo",entry["pose"]) if entry else None
    axis = unique(h,"paper_stem_mobile_axis")
    challenge = unique(h,"paper_stem_mobile_displacement")
    native_labels = {}
    if axis is not None:
        diagnostics = optical_record(h,axis,fit,inputs)
        if axis.get("after_frame") and model:
            shape,stem,radius,sources = reference(path,model)
            inputs.update(fingerprints(sources))
            for key in ("frame","after_frame"):
                data = rgbd(Path(axis[key]))
                native_labels[key+"_nominal_intercept_m"] = jaw_intercept(stem_in_shell(shape,stem,data["tcp"],data["base"]))
    else:
        diagnostics = {}
    vote = unique(h,"task_policy_step",guard_state="at_stem")
    pre = unique(h,"paper_stem_pre_vla_observation")
    recheck = unique(h,"paper_stem_post_vla_recheck")
    native_clear = unique(h,"paper_bilateral_clearance_verified")
    if case is not None and case["mode"]=="post" and pre is not None:
        raise ValueError("Timing control unexpectedly contains the pre-vote intervention")
    if recheck and (not vote or axis is None or rgbd(Path(axis["after_frame"]))["stamp"]>=vote["wrist_stamp_ns"] or
                    rgbd(Path(axis["frame"]))["stamp"]!=pre["stamp_ns"] or recheck["sim_time"]<vote["sim_time"]):
        raise ValueError("Action is not based on a newer post-alignment observation")
    contact = unique(h,"stem_contacts_confirmed",model=model)
    counts = native_pad_counts(contact,model) if contact else [0,0]
    detached = unique(h,"stem_detached_from_tree",model=model)
    release = unique(h,"task_policy_step",action="RELEASE",guard_state="over_tray",accepted=True,model=model)
    deposited = unique(h,"fruit_deposited",model=model)
    finished = unique(h,"vla_task_completed",model=model)
    retained = unique(events,"mobile_cargo_verified",model=model)
    allowed = None
    if (contacts_valid:=all(x>0 for x in counts)) and detached and deposited and release and detached["sim_time"]<release["sim_time"]<=deposited["sim_time"]:
        allowed = (model,int(release["sim_time"]*1e9))
    pairs = chassis(path/"base_contacts.jsonl",mission["manifest"]["mobile_research"]["contact_topics"],allowed)
    ok = (code==0 and mission["status"]=="mobile_cargo_succeeded" and entry is not None and exit_ is not None and
          contacts_valid and allowed is not None and finished is not None and finished["scripted_demonstration"] is False and
          retained is not None and retained["inside"] is True and mission["harvested"]==[model] and
          bound is not None and challenge is not None and abs(challenge["actual_local_m"][1]-.004)<=.0006 and
          native_clear is not None and native_clear["passed"] and vote is not None and vote["action"]=="CLOSE" and vote["policy"]=="SmolVLA" and
          (pre is None or (recheck is not None and recheck["passed"] is True)) and pairs["instrumented"] and not pairs["unexpected"])
    if code==0 and not ok:
        raise ValueError("Process succeeded without all original recognition, motion, contact and payload evidence")
    return dict(status=mission["status"],error=mission.get("error"),angle=angle,process_exit=code,full_task=ok,binding=bound,
                optional_views=[p for p in h if p["event"]=="paper_stem_adaptive_view"],axis=axis,diagnostics=diagnostics,
                native_stem_length_m=stem if (axis and model and axis.get("after_frame")) else None,
                geometry_metrics=native_labels,policy_at_stem=vote,ingress=entry,egress=exit_,bilateral=counts,contacts=pairs,cargo=retained)


def run(args):
    pilot_cfg, matches = read(args.protocol),read(args.matched/"protocol.json")
    require_hashes(pilot_cfg["inputs"]|matches["inputs"])
    selected = read(args.fit)
    require_hashes(selected["plan"])
    late = get_terminal(Path(selected["late"]))
    core = fingerprints([Path(__file__),args.protocol,args.fit,args.matched/"protocol.json"])
    pilot = audit(args.pilot,args.pilot_code,matches["site"],late,core)
    rows = []
    for case in matches["cases"]:
        path = args.matched/case["id"]
        ledger = path.with_suffix(".json")
        if not ledger.is_file():
            raise FileNotFoundError(f"No exited attempt registered yet: {ledger}")
        result = read(ledger)
        if result["protocol_sha256"]!=file_hash(args.matched/"protocol.json") or result["case"]!=case:
            raise ValueError("Unexpected matched trial metadata")
        core.update(fingerprints([ledger]))
        rows.append(dict(case=case,**audit(path,result["process_exit"],matches["site"],late,core,case=case)))
    save(args.output,dict(sources=core,pilot=pilot,matched=rows,scope="Local Gazebo; exploratory same-fruit angle/timing study only."))
    print(json.dumps([dict(case=r["case"]["id"],full=r["full_task"],extra=len(r.get("optional_views",[])),error=r.get("error")) for r in rows]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol","pilot","matched","fit","output"):
        p.add_argument("--"+name,type=lambda x:Path(x).resolve(),required=True)
    p.add_argument("--pilot-code",type=int,required=True)
    torch.set_num_threads(2)
    run(p.parse_args())


if __name__=="__main__":
    main()
