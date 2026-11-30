"""Enroll signed four-camera approaches that steer a separately witnessed grip point into view."""

import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .build_orchard_panorama import joined
from .continuous_chunk import EXECUTE_STEPS,MAX_GAP_M,MAX_JOINT_AGE_NS,PERIOD_NS
from .continuous_dataset import age_allowed,sha256
from .native_joint_chunk import NativeChunk
from .orchard_overview_panorama import SCOPE
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save
from .parked_scene import CAMERA,TCP,WRIST_FOV,wrist_orientation_in_shell
from .project_verified_jaw_closure import physical_witness


SCHEMA="original-four-camera-physical-visibility-course-v1"
EARLY={"launch","approach","curved_approach"}
FRUSTUM=np.tan(WRIST_FOV/2.)*np.asarray([1.,.75])
NEAR=0.105


def metrics(x,r,point):
    location=x+r.apply(CAMERA-TCP)
    rays=(r*wrist_orientation_in_shell()).inv().apply(point-location)
    distance=np.linalg.norm(x-point,axis=-1)
    depth=rays[...,0]
    pointing=depth/np.maximum(np.linalg.norm(rays,axis=-1),.005)
    floor=np.maximum(depth[...,None],.001)*FRUSTUM
    inside=(depth>=.020)&(depth<=3.)&np.all(np.abs(rays[...,1:])<=floor,axis=-1)
    return distance,pointing,inside


def movement_class(start_distance,start_aim,visible,end_distance,end_aim,end_visible):
    approach=start_distance-end_distance
    turn=end_aim-start_aim
    if not visible and start_distance>=NEAR and (turn>=.018 or (end_visible and turn>=.004)) and approach>=-.015:
        return "acquire"
    if visible and start_distance<=.25 and approach>=.006 and turn>=-.025:
        return "align"
    return None


def build(a):
    manifest=a.data/"manifest.json"
    source,lab,registry=map(read,(manifest,a.labels,a.admission))
    if (Path(lab["source_manifest"])!=manifest or not lab.get("jaw_closure_projection") or
            lab["inputs"].get(str(a.urdf))!=sha256(a.urdf)):
        raise ValueError("Require the exact signed mounted action bank and verified jaw labels")
    pins=lab["inputs"]|registry["inputs"]|fingerprints([manifest,a.labels,a.admission,a.urdf,Path(__file__)])
    pins|={str(a.data/x):h for x,h in source["bundles"].items()}
    require_hashes(pins)
    records={r["recording"]:r for r in registry["recordings"]
             if r.get("physical_scope","complete") in ("complete","pretransfer_only")}
    held={r["tree"] for r in source["rows"] if r["split"]!="train"}
    with np.load(a.data/"actions.npz",allow_pickle=False) as f,np.load(lab["arrays"],allow_pickle=False) as s:
        states,labels,valid=f["state"],s["labels"],s["eligible"]
    tapes=defaultdict(list)
    for i,(r,legal) in enumerate(zip(source["rows"],valid,strict=True)):
        if legal and r["split"]=="train" and r["scope"]==SCOPE and r["stage"] in EARLY and r["tape"] in records:
            tapes[r["tape"]].append(i)
    arm=NativeChunk(a.urdf)
    rows=[]
    for key,ids in sorted(tapes.items()):
        record,tape=records[key],Path(key)
        if (record["tree"] in held or any((source["rows"][i]["tree"],source["rows"][i]["site"])!=
                (record["tree"],record["site"]) for i in ids)):
            raise ValueError("Do not incorporate held trees in the physical contact curriculum")
        samples,side,grip,_,proof,proof_path=physical_witness(tape.parents[1],record)
        near=[r for t,r in samples.items() if 0<=grip-t<=125_000_000 and age_allowed(r,"feedback_ns",MAX_JOINT_AGE_NS)]
        if not near:
            continue
        contact=max(near,key=lambda r:r["feedback_ns"])
        point=np.asarray(contact["measured"][:3],dtype=float)
        sub=[]
        for i in ids:
            t=source["rows"][i]["time_ns"]
            if t+EXECUTE_STEPS*PERIOD_NS>=grip or states[i,7]<.78*MAX_GAP_M:
                continue
            row=samples[t]
            gaze=joined(row,side[t],t)
            joints=np.asarray(row["measured_joints"])
            if (gaze is None or not age_allowed(row,"feedback_ns",MAX_JOINT_AGE_NS)
                    or not np.allclose(np.r_[row["measured"],joints[:6]],states[i],rtol=0.,atol=1.e-7)
                    or any(str(tape/n) not in pins for n in (row["wrist"],row["overview"],*gaze.values()))):
                raise ValueError("The aligned action no longer belongs to the signed stereo/proprioception packet")
            _,forecasts,_=arm.decode(states[i],labels[i])
            end,rotation=arm.arm.pose(forecasts[EXECUTE_STEPS-1])
            initial=metrics(states[i,:3],Rotation.from_quat(states[i,3:7]),point)
            future=metrics(end,rotation,point)
            kind=movement_class(*initial,*future)
            if kind is not None:
                sub.append(dict(index=i,time_ns=t,kind=kind,site=record["site"],tree=record["tree"],
                    tape=key,point_from_later_observed_grip=point.tolist(),grip_feedback_ns=contact["feedback_ns"],
                    range_gain_m=float(initial[0]-future[0]),aim_gain=float(future[1]-initial[1]),
                    enters_frame=bool(not initial[2] and future[2])))
        if sub:
            rows.extend(sub)
            pins |= proof | fingerprints([proof_path,tape/"samples.jsonl",tape/"side_lenses.jsonl"])
    counts=Counter(r["kind"] for r in rows)
    trees={k:len({r["tree"] for r in rows if r["kind"]==k}) for k in ("acquire","align")}
    if min(trees.values())<3 or min(counts.get(k,0) for k in trees)<20:
        raise ValueError(f"Insufficient independently witnessed course diversity: {counts}, {trees}")
    require_hashes(pins)
    save(a.output,dict(schema=SCHEMA,manifest=str(manifest),rows=rows,counts=dict(counts),trees=trees,inputs=pins,
         scope="Historical TCP near opposed physical grip is a training-only reference. Frustum is not an occlusion label. "
               "Only original RGB, language and measured proprioception may reach the deployed VLA."))
    print(json.dumps(dict(counts=counts,trees=trees,entries=sum(r["enters_frame"] for r in rows))),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","labels","admission","urdf","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    build(p.parse_args())
