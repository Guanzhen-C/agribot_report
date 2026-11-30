"""Verify capture-only camera frames against the independent sampled joint journal."""

import argparse
from collections import deque
import json
import math
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .contact_protocol import OPEN_M
from .heldout_results import unique
from .joint_stations import read, save
from .mobile_optical_synchrony import HALF_ERROR_M
from .orchard_measured_repair import eligible_frame
from .orchard_pregrasp_capture import SCHEMA
from .orchard_phase_probe import MAX_SIM_NS, MIN_SPACING_NS, agree
from .orchard_pre_exposure_schedule import METHOD, WRIST_MODE


def selected_feedback(path):
    items={}
    samples=deque(maxlen=160)
    with path.open() as stream:
        for line,entry in enumerate(stream,1):
            row=json.loads(entry)
            if row["kind"]=="joint":
                samples.append((row["stamp_ns"],row["jaws_m"]))
                continue
            t=row["depth_stamp_ns"]
            if (row["kind"]!="selected" or t in items or max(s[0] for s in samples)!=row["ready_through_ns"] or
                    eligible_frame(samples,t,row["measured_jaws_m"])!=(row["joint_stamp_ns"],row["joint_jaws_m"])):
                raise ValueError("Actual bracketing joint exposure was not reproduced")
            items[t]=dict(line=line,joint_ns=row["joint_stamp_ns"],jaw_m=row["joint_jaws_m"])
    return items


def native_vote(row,meta,joints,signed):
    from task_vla_wire import Action, SCHEMA as NO_VISUAL, STATE_DIM, task_views, visual_feedback

    t=row["wrist_ns"]
    raw,packed=map(Path,(row["raw"],row["encoded"]))
    require_hashes(row["files"])
    signed.update(row["files"])
    with np.load(raw,allow_pickle=False) as f,np.load(packed,allow_pickle=False) as p:
        if (int(f["depth_stamp_ns"])!=t or int(f["overview_stamp_ns"])!=row["overview_ns"] or
                f["tcp_in_base"].tolist()!=row["tcp"] or f["base_in_world"].tolist()!=row["body"] or
                t not in joints or np.max(abs(f["joint_positions"][-2:]-OPEN_M))>HALF_ERROR_M):
            raise ValueError("Image, actual measured jaws and raw pose are not from a single observation")
        views=task_views(f["wrist_rgb"],f["wrist_depth_m"],f["overview_rgb"])
        if meta["view_schema"]!=NO_VISUAL:
            views,_=visual_feedback(views,np.zeros(STATE_DIM,dtype=np.float32))
        if not np.array_equal(p["views"],views) or not np.isfinite(p["state"]).all():
            raise ValueError("The reported model image must be the native camera evidence")
    scores=np.asarray(row["scores"],dtype=np.float32)
    if scores.shape!=(len(Action),) or not np.isfinite(scores).all():
        raise ValueError("Invalid original VLA score vector")
    second,highest=np.argsort(scores)[-2:]
    margin=float(scores[highest]-scores[second])
    if (row["action"],row["margin"],row["accepted"])!=(Action(int(highest)).name,margin,margin>=meta["min_margin"]):
        raise ValueError("Reported action is not the actual frozen output")
    return row|dict(joint_proof=joints[t])


def audit(root,out):
    protocol=root/"protocol.json"
    cfg=read(protocol)
    job=cfg["job"]
    require_hashes(cfg["inputs"]|job["inputs"])
    if cfg["schema"]!=SCHEMA:
        raise ValueError("Use the locked observation-only capture")
    tree=job["tree"]
    run=Path(job["branch"])/f"tree_{tree:03d}"/METHOD/"runs"/f"tree_{tree:03d}_{WRIST_MODE}"
    raw,mission,journal,commands=(run/q for q in ("harvest.json","mission.json","whole_task/frame_acceptance.jsonl","arm_commands.jsonl"))
    native=read(raw)
    meta=native["vla"]
    inputs=cfg["inputs"]|job["inputs"]|fingerprints([protocol,raw,mission,journal,commands,Path(__file__)])
    checkpoint={meta["adapter"]:meta["adapter_sha256"]}
    require_hashes(checkpoint)
    inputs |= checkpoint
    joints=selected_feedback(journal)
    log=native["events"]
    votes=[native_vote(v,meta,joints,inputs) for v in log if v["event"]=="orchard_pregrasp_vote"]
    done=unique(log,"orchard_pregrasp_capture_done")
    identity=unique(log,"paper_visual_target_bound")
    moves=[m for m in log if m["event"]=="orchard_pregrasp_probe_move"]
    if ([v["label"] for v in votes]!=["original","same_pose","probe","probe"] or
            [m["phase"] for m in moves]!=["retreat","restore_after_capture"] or not done or
            not identity or identity["site"]!=job["site"] or read(mission)["physical_can"] or
            any(e["event"]=="task_action_executed" and e["action"]!="PREGRASP" for e in log)):
        raise ValueError("Capture changed target or proceeded beyond the registered observation boundary")
    delta=[math.dist(v["tcp"][:3],votes[0]["tcp"][:3]) for v in votes]
    stamps=[v["wrist_ns"] for v in votes]
    if (stamps!=[done["original_ns"],done["same_pose_ns"],*done["retreated_ns"]] or
            min(b-a for a,b in zip(stamps,stamps[1:]))<MIN_SPACING_NS or delta[1]>.0015 or
            any(not .015<=m<=.021 for m in delta[2:]) or moves[-1]["to_ns"]-stamps[0]>MAX_SIM_NS or
            any(m["position_error_m"]>.0015 or m["orientation_error_rad"]>.012 or m["base_error_m"]>.004 for m in moves) or
            not stamps[1]<=moves[0]["from_ns"]<moves[0]["to_ns"]<stamps[2]<stamps[3]<=moves[-1]["from_ns"]):
        raise ValueError("The measured sampling and wrist motion do not establish comparable stages")
    save(out,dict(inputs=inputs,run=str(run),tree=tree,site=job["site"],park=job["park"],test_only=True,
                  margin=meta["min_margin"],votes=votes,measured_shift_m=delta,motion=moves,scope=cfg["scope"],
                  two_native_advances_after_retreat=agree(votes[2:],meta["min_margin"])))
    print(json.dumps(dict(frames=len(votes),observed_margins=[q["margin"] for q in votes],delta_mm=[1000*d for d in delta],
        retracted_time_s=(stamps[-1]-stamps[0])*1e-9,return_error_mm=1000*moves[-1]["position_error_m"])),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=lambda s:Path(s).resolve())
    p.add_argument("--output",required=True,type=lambda s:Path(s).resolve())
    a=p.parse_args()
    audit(a.root,a.output)
