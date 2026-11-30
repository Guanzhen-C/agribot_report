"""Replay the frozen VLA on actual paired Gazebo observations, with no action execution."""

import argparse
import base64
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .contact_protocol import OPEN_M
from .joint_stations import read, save
from .orchard_phase_probe import MIN_SPACING_NS, agree
from .orchard_pregrasp_pairs import CHOICES, MAX_CHOICE_S, RETRACTION_M, SCHEMA
from .stem_match_plan import comparable, pose_gap


SCORED = "paired-frozen-vla-view-utility-v1"


def extract(obs,expected,record,signed):
    p=Path(obs["path"])
    require_hashes({str(p):obs["sha256"]})
    signed[str(p)]=obs["sha256"]
    with np.load(p,allow_pickle=False) as data:
        frame={k:data[k] for k in ("wrist_rgb","wrist_depth_m","overview_rgb","wrist_rgb_ns","depth_ns",
               "overview_ns","joint_ns","joints","tcp_in_base","base_in_world")}
    stamp=int(frame["depth_ns"])
    if ([stamp,int(frame["overview_ns"])]!=obs["matched_ns"] or not 0<=stamp-int(frame["joint_ns"])<=55_000_000 or
            abs(stamp-int(frame["wrist_rgb_ns"]))>65_000_000 or abs(stamp-int(frame["overview_ns"]))>160_000_000 or
            not comparable(frame["tcp_in_base"],frame["base_in_world"],expected,record["body"]) or
            max(abs(frame["joints"][-2:]-OPEN_M))>.0004 or obs["phase"]!="pregrasp" or
            math.dist(obs["socket_world"],record["socket_world"])>.001):
        raise ValueError("The captured view violates the original open-jaw, pose, identity or clock envelope")
    return frame


def pack(frame,schema):
    from task_vla_wire import GripFeedback, encode_feedback, task_views

    tcp=frame["tcp_in_base"]
    q=frame["joints"][:6]
    fields=[*(frame["joints"][-2:]/OPEN_M),*(2*tcp[:3]),*Rotation.from_quat(tcp[3:]).apply([0.,0.,1.]),
            *np.sin(q),*np.cos(q),1.,0.,0.,0.]
    # One marked target, open jaw, no contact, no release or transfer phase.
    return encode_feedback(np.asarray(fields,np.float32),task_views(frame["wrist_rgb"],frame["wrist_depth_m"],
                           frame["overview_rgb"]),GripFeedback(),schema)


def native_output(scores,margin):
    from task_vla_wire import Action

    s=np.asarray(scores,dtype=np.float32)
    if s.shape!=(len(Action),) or not np.isfinite(s).all():
        raise ValueError("Nonfinite or malformed native model output")
    k,j=np.argsort(s)[-2:]
    gap=float(s[j]-s[k])
    return dict(action=Action(int(j)).name,margin=gap,accepted=gap>=margin,scores=s.tolist())


def evaluate(policy,frame):
    from task_vla_wire import ANNOTATED_INSTRUCTION, Action

    images,state=pack(frame,policy.metadata["view_schema"])
    out=policy.request(dict(views=base64.b64encode(images.tobytes()).decode("ascii"),
                            state=state.tolist(),instruction=ANNOTATED_INSTRUCTION))
    result=native_output(out["scores"],policy.metadata["min_margin"])
    if float(out["margin"])!=result["margin"] or Action(out["action"]).name!=result["action"]:
        raise ValueError("Offline packed input and original VLA score vector do not agree")
    return result|dict(wrist_ns=int(frame["depth_ns"]),overview_ns=int(frame["overview_ns"]),
                       tcp=frame["tcp_in_base"].tolist(),latency_ms=out["latency_ms"])


def files_in_context(job,record,body,signed):
    r=read(record)
    context=r["context"]
    if context not in job["contexts"]:
        raise ValueError("Pose order was not set before data collection")
    if r["status"]!="captured":
        return None
    root={k:r[k] for k in ("origin","body","retreat","canonical_axis","socket_world")}
    if root["body"]!=body or set(r["actions"])!=set(CHOICES):
        raise ValueError("Incomplete decision menu or inconsistent parked proof")
    translation=np.subtract(r["origin"][:3],r["retreat"][:3])
    if not np.allclose(translation,RETRACTION_M*np.asarray(r["canonical_axis"]),rtol=0.,atol=1e-8):
        raise ValueError("Axial motion differs from the registered retreat")
    start=extract(r["initial"],r["origin"],root,signed)
    shots={}
    previous=int(start["depth_ns"])
    for option in context["order"]:
        entry=r["actions"][option]
        if (not previous<=entry["begin_ns"]<entry["end_ns"] or entry["end_ns"]-entry["begin_ns"]>MAX_CHOICE_S*1e9 or
                not comparable(entry["after_tcp"],r["body"],r["origin"],body)):
            raise ValueError("An intervention did not return to the original measured context in time")
        expected=r["retreat"] if option=="retreat" else r["origin"]
        frames=[extract(f,expected,root,signed) for f in entry["frames"]]
        ts=[int(f["depth_ns"]) for f in frames]
        if len(ts)!=2 or not entry["begin_ns"]<ts[0]<ts[1]<=entry["end_ns"] or ts[1]-ts[0]<MIN_SPACING_NS:
            raise ValueError("A view intervention reused an already counted image")
        previous=entry["end_ns"]
        shots[option]=frames
    return r,start,shots


def score(root,output):
    from vla_wire import connect_vla

    p=root/"protocol.json"
    cfg=read(p)
    require_hashes(cfg["inputs"])
    if cfg["schema"]!=SCHEMA:
        raise ValueError("Use only the frozen native data")
    output.mkdir(exist_ok=False,parents=True)
    signed=cfg["inputs"]|fingerprints([p,Path(__file__)])
    rows=[]
    counts=Counter()
    fold_counts={k:Counter() for k in cfg["partitions"]}
    with connect_vla(Path(cfg["adapter"]),output/"smolvla.log",whole_task=True) as policy:
        meta=policy.metadata
        if not meta.get("supports_annotated_target") or meta["min_margin"]!=.12 or meta["adapter_sha256"]!=signed[cfg["adapter"]]:
            raise ValueError("The original annotated action policy or entry margin changed")
        for job in cfg["jobs"]:
            ledger=root/"attempts"/(job["id"]+".json")
            if not ledger.is_file():
                raise ValueError("Finish the frozen collection before scoring it")
            report=read(ledger)
            require_hashes(report["inputs"])
            if report["job"]!=job:
                raise ValueError("Acquisition does not match the registered fruit, park and order")
            signed |= report["inputs"]|fingerprints([ledger])
            bay=root/job["id"]
            counts["trees"]+=1
            fold_counts[job["fold"]]["trees"]+=1
            counts["launched_contexts"]+=len(report["records"])
            available=[]
            fixed_base=None
            covered=set()
            for record in map(Path,report["records"]):
                rp=read(record)
                cid=rp["context"]["index"]
                if cid in covered:
                    raise ValueError("Each registered context can only be counted once")
                covered.add(cid)
                if fixed_base is None:
                    fixed_base=rp["body"]
                available.append(files_in_context(job,record,fixed_base,signed))
            if not any(r is not None for r in available):
                counts["unusable_trees"]+=1
                continue
            raw=read(bay/"harvest.json")
            manifest=read(bay/"scene/rdk/mission.json")
            if (manifest["can_required_for_motion"] or manifest["hpm6750_enabled"] or
                    manifest["paper_target_site"]!=job["site"] or raw["harvested"] or
                    any(e["event"] in ("task_action_executed","stem_detached_from_tree","stem_contacts_confirmed") for e in raw["events"])):
                raise ValueError("The acquisition is for observations; it may not execute a grasp or change targets")
            values=[]
            for r,frame,actions in (item for item in available if item is not None):
                first=evaluate(policy,frame)
                observed={}
                for key,images in actions.items():
                    outs=[evaluate(policy,v) for v in images]
                    completed=agree(outs,meta["min_margin"])
                    record=r["actions"][key]
                    observed[key]=dict(accepted_pair=completed,votes=outs,planned_s=r["reserve_s"][key],
                         measured_s=(record["end_ns"]-record["begin_ns"])*1e-9,raw=record["frames"])
                uncertain=not first["accepted"] and first["action"] in ("LEFT","RIGHT","ADVANCE")
                values.append(dict(tree=job["tree"],site=job["site"],fold=job["fold"],context=r["context"],
                     first=first,initial=r["initial"],uncertain=uncertain,options=observed))
                count=fold_counts[job["fold"]]
                count["complete_pairs"]+=1
                count["uncertain"]+=uncertain
                for key in CHOICES:
                    count[key+"_accepted"]+=observed[key]["accepted_pair"]
                count["disagreement"]+=observed["stay"]["accepted_pair"]!=observed["retreat"]["accepted_pair"]
            rows.extend(values)
            out=output/(job["id"]+".json")
            save(out,dict(job=job,rows=values))
            signed |= fingerprints([out])
            print(json.dumps(dict(tree=job["tree"],fold=job["fold"],pairs=len(values),
                                 uncertain=sum(r["uncertain"] for r in values))),flush=True)
    save(output/"scores.json",dict(schema=SCORED,inputs=signed,native_model=meta,rows=rows,folds=cfg["partitions"],
        counts=counts|{"captured_pairs":len(rows)},fold_counts=fold_counts,scope="Observed RGB-D and synchronous measured "
        "joints from physically executed observation trajectories. These scores are retrospective frozen VLA inference, "
        "not a runtime command, task outcome, contact label, or evidence that an unchosen action was executed."))
    print(json.dumps(dict(counts=counts,folds=fold_counts)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    score(a.root,a.output)
