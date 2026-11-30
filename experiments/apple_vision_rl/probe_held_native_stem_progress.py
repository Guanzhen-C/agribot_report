"""Replay two VLA checkpoints on the same actual orchard frames, without actuation."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import torch

from . import probe_held_sampled_pinch_progress as stock
from .continuous_chunk import EXECUTE_STEPS, MAX_GAP_M, integrate
from .continuous_time_scaling import Denied, compile_timed_prefix
from .native_joint_policy_wire import cert_solver
from .paper.approach_capture import fingerprints, require_hashes
from .paper.limit_guarded_native_vla import reserves
from .parked_scene import FINGERS, JOINTS
from .probe_held_fifth_axis_reserve import measured_feedback


FRAMES = (0,4,8,24,64,112)
CONDITIONS = ("authentic", "wrist_detail_removed", "panorama_detail_removed")


def control_views(images, condition):
    if condition == "authentic":
        return images
    if condition not in CONDITIONS:
        raise ValueError("Unknown optical control")
    i, band = (0,slice(32,224)) if condition == CONDITIONS[1] else (1,slice(None))
    altered = images.copy()
    for n,frame in enumerate(images[:,i,:,band,:]):
        photo = Image.fromarray(np.ascontiguousarray(frame.transpose(1,2,0)))
        shade = photo.resize((8,6) if i == 0 else (8,8),Image.Resampling.BOX)
        blurred = shade.resize(photo.size,Image.Resampling.BILINEAR)
        altered[n,i,:,band,:] = np.asarray(blurred).transpose(2,0,1)
    return altered


def advance(state, pose, target):
    return float(1000*(np.linalg.norm(state[:3]-target)-np.linalg.norm(pose[:3]-target)))


def mechanical(actor,state,action,joints,feedback,time,bounds,target):
    stock.check_certificate(actor.native,state,action,joints)
    prediction = integrate(state[:8],action)[:EXECUTE_STEPS]
    row = dict(raw_gain_mm=advance(state,prediction[-1],target),
               raw_open=bool(prediction[:,7].min()>=.82*MAX_GAP_M), checked_segments=0)
    try:
        result = compile_timed_prefix(state[:8],action,time,time,measured_feedback(feedback,*bounds[:2]),*bounds,
                                      cert_solver(state[:8],action,joints),lambda _:True,actor.native.arm.pose)
    except (Denied,ValueError) as exc:
        return row | dict(mechanical_rejection=str(exc))
    if not reserves(result,bounds)[-1]:
        return row | dict(mechanical_rejection="joint reserve")
    return row | dict(mechanical_gain_mm=advance(state,result.segments[-1]["goal"],target),
                      checked_segments=len(result.segments))


def summarize(rows):
    output = {}
    for condition in CONDITIONS:
        data = [r for r in rows if r["condition"]==condition]
        full = [r["mechanical_gain_mm"] for r in data if r["checked_segments"]==EXECUTE_STEPS]
        output[condition] = dict(samples=len(data),positive_raw=sum(r["raw_gain_mm"]>2. for r in data),
            median_raw_gain_mm=float(np.median([r["raw_gain_mm"] for r in data])),
            complete_mechanical_prefixes=len(full), positive_complete=sum(v>2. for v in full),
            median_complete_gain_mm=float(np.median(full)) if full else None)
    index = {(r["frame"],r["seed"],r["condition"]):r for r in rows}
    for condition in CONDITIONS[1:]:
        paired = [r["raw_gain_mm"]-index[r["frame"],r["seed"],condition]["raw_gain_mm"]
                  for r in rows if r["condition"]=="authentic"]
        output[condition]["authentic_minus_control_gain_mm"] = float(np.median(paired))
    return output


def run(a):
    witness = stock.read(a.alignment)
    episode = a.route/"episodes"/witness["site"]
    pins, feedback = {}, {}
    for i in FRAMES:
        path = episode/f"chunk_{i:04d}.npz"
        hashrow = fingerprints([path])
        if witness["inputs"].get(str(path)) != hashrow[str(path)]:
            raise ValueError("Every replay frame must occur in the signed original Gazebo stop")
        with np.load(path,allow_pickle=False) as p:
            feedback[i] = (p["joints"], int(p["sampled_ns"]))
        pins |= hashrow
    info = {j.get("name"):j.find("limit") for j in ET.parse(a.urdf).getroot().findall("joint")}
    bounds = [np.asarray([float(info[n].get(k)) for n in JOINTS+FINGERS]) for k in ("lower","upper","velocity")]
    write = stock.save

    @torch.inference_mode()
    def replay(actor,images,states,target,_axis):
        rows = []
        for c in CONDITIONS:
            camera = control_views(images,c)
            for seed in stock.SEEDS:
                actions = actor.predict_native(camera,states,[stock.PROMPT]*len(states),
                                               generator=torch.Generator().manual_seed(seed))
                for i,state,(action,path,_) in zip(FRAMES,states,actions,strict=True):
                    q,t = feedback[i]
                    if not np.array_equal(q[:6],state[8:]):
                        raise ValueError("Use the actual measured starting state")
                    result = mechanical(actor,state,action,path,q,t,bounds,target)
                    rows.append(result | dict(condition=c,frame=i,seed=seed))
        counts = summarize(rows)
        print(json.dumps(counts),flush=True)
        return dict(counts=counts,samples=rows)

    def save(path,doc):
        doc |= dict(inputs=doc["inputs"]|pins|fingerprints([Path(__file__)]),
            scope="Original four-camera and encoder playback with fixed model noise. Detail-removed controls are "
            "deliberately altered images, not independent orchard runs. Exact time/rate/position/joint-reserve checks, "
            "no collision approval, physical motion, inference target fields or harvest claim.")
        require_hashes(doc["inputs"])
        return write(path,doc)

    with (patch.object(stock,"BATCHES",FRAMES),patch.object(stock,"sample",replay),patch.object(stock,"save",save)):
        stock.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("alignment","route","training","urdf","before","after","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    torch.set_num_threads(2)
    run(p.parse_args())
