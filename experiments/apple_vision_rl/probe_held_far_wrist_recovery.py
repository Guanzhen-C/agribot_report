"""Compare signed VLA checkpoints on the same far-outside-wrist observations."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
import torch

from . import probe_held_sampled_pinch_progress as replay
from .continuous_chunk import EXECUTE_STEPS, MAX_GAP_M, integrate
from .continuous_time_scaling import Denied, compile_timed_prefix
from .export_far_wrist_recovery import ray, separation
from .native_joint_policy_wire import cert_solver
from .paper.approach_capture import fingerprints, require_hashes
from .paper.audit_orchard_approach_progress import registered_point
from .paper.joint_stations import read
from .paper.limit_guarded_native_vla import reserves
from .parked_scene import FINGERS, JOINTS
from .probe_held_fifth_axis_reserve import measured_feedback
from .probe_held_native_stem_progress import CONDITIONS, control_views


VIEWS = (CONDITIONS[0],CONDITIONS[2])


def enroll(a):
    d,v = read(a.alignment),read(a.visibility)
    top = a.route/"episodes"/d["site"]
    terminal = top/"route_stop_result.json"
    actual = read(terminal)
    prior = d["teacher"]
    target = registered_point(prior["tcp"][:3],prior["base"],actual["parked_base_in_world"])
    if v["site"]!=d["site"] or actual["tray"] or any(d["inputs"].get(k,kval)!=kval for k,kval in v["inputs"].items()):
        raise ValueError("Require the exact same signed stopped independent route and original geometry")
    pins = v["inputs"]|fingerprints([a.visibility,terminal,Path(__file__)])
    rows = ([],[])
    packet = {}
    for r in v["records"]:
        w = r["views"]
        if r["state"]!="before_first_empty_close" or w["wrist"]["stem"]["opaque_canopy_clear"] or not any(
                w[k]["stem"]["opaque_canopy_clear"]>=3 for k in ("center","left","right")):
            continue
        f = top/r["frame"]
        key = str(f)
        if pins.get(key)!=d["inputs"].get(key) or d["inputs"].get(key)!=fingerprints([f])[key]:
            raise ValueError("No candidate frame may come from outside the original sealed trajectory")
        i = int(f.stem.removeprefix("chunk_"))
        with np.load(f,allow_pickle=False) as rec:
            actual_pose = rec["measured"]
            deg = separation(ray(actual_pose,target))
            if actual_pose[7]<.82*MAX_GAP_M or np.linalg.norm(actual_pose[:3]-target)<.18 or deg<60.:
                continue
            packet[i] = (rec["joints"],int(rec["sampled_ns"]),deg)
            rows[int(deg>=90.)].append(i)
    if min(map(len,rows))<3:
        raise ValueError("Need several actual extreme and intermediate open-wrist contexts")
    indices = tuple(sorted(i for pool in rows for i in (pool[k] for k in np.linspace(0,len(pool)-1,4,dtype=int))
                           if i in packet))
    return tuple(sorted(set(indices))),packet,pins


def summarize(rows):
    def describe(group):
        checked = [r for r in group if r["certified_segments"]==EXECUTE_STEPS]
        return dict(n=len(group),positive_raw=sum(r["raw_gain_deg"]>1. and r["open_prefix"] for r in group),
                    median_raw_gain_deg=float(np.median([r["raw_gain_deg"] for r in group])),
                    complete_rate_reserve=len(checked),positive_open_mechanical=sum(
                        r["checked_gain_deg"]>1. and r["open_prefix"] for r in checked),
                    median_mechanical_gain_deg=float(np.median([r["checked_gain_deg"] for r in checked])) if checked else None)
    parts = {view:describe([r for r in rows if r["view"]==view]) for view in VIEWS}
    for view in VIEWS:
        parts[view]["rear_hemisphere"] = describe([r for r in rows if r["view"]==view and r["start_deg"]>=90.])
    actual,blurred = ({(r["frame"],r["seed"]):r for r in rows if r["view"]==v} for v in VIEWS)
    parts["paired_unaltered_minus_blurred_deg"] = float(np.median([
        actual[k]["raw_gain_deg"]-blurred[k]["raw_gain_deg"] for k in actual]))
    return parts


def run(a):
    frames,feedback,pins = enroll(a)
    nodes = {j.get("name"):j.find("limit") for j in ET.parse(a.urdf).getroot().findall("joint")}
    bounds = [np.asarray([float(nodes[n].get(k)) for n in JOINTS+FINGERS]) for k in ("lower","upper","velocity")]
    save = replay.save

    @torch.inference_mode()
    def proposals(actor,images,states,target,_axis):
        rows = []
        for view in VIEWS:
            data = control_views(images,view)
            for seed in replay.SEEDS:
                batch = actor.predict_native(data,states,[replay.PROMPT]*len(states),
                                        generator=torch.Generator().manual_seed(seed))
                for i,s,(actions,joints,_) in zip(frames,states,batch,strict=True):
                    replay.check_certificate(actor.native,s,actions,joints)
                    raw,t,deg = feedback[i]
                    if not np.array_equal(raw[:6],s[8:]):
                        raise ValueError("The held mechanical certificate must use the actually measured encoder state")
                    predicted = integrate(s[:8],actions)[:EXECUTE_STEPS]
                    entry = dict(view=view,seed=seed,frame=i,start_deg=deg,
                                 raw_gain_deg=deg-separation(ray(predicted[-1],target)),
                                 open_prefix=bool(predicted[:,7].min()>=.82*MAX_GAP_M),certified_segments=0)
                    try:
                        compiled = compile_timed_prefix(s[:8],actions,t,t,measured_feedback(raw,*bounds[:2]),*bounds,
                                        cert_solver(s[:8],actions,joints),lambda _:True,actor.native.arm.pose)
                    except (Denied,ValueError) as exc:
                        entry["mechanical_rejection"] = str(exc)
                    else:
                        if reserves(compiled,bounds)[-1]:
                            entry |= dict(certified_segments=len(compiled.segments),
                                checked_gain_deg=deg-separation(ray(compiled.segments[-1]["goal"],target)))
                    rows.append(entry)
        return dict(counts=summarize(rows),samples=rows)

    def signed(path,doc):
        if any(pins[k]!=doc["inputs"][k] for k in pins.keys()&doc["inputs"].keys()):
            raise ValueError("Visual and actuator proofs disagree")
        doc |= dict(inputs=doc["inputs"]|pins,scope="Recorded holdout observations with only offline geometric scoring. "
                    "The blurred panorama is a paired control. No physical motion, collision approval or harvesting claim.")
        require_hashes(doc["inputs"])
        return save(path,doc)

    with (patch.object(replay,"BATCHES",frames),patch.object(replay,"sample",proposals),patch.object(replay,"save",signed)):
        replay.run(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("alignment","route","training","urdf","before","after","visibility","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    torch.set_num_threads(2)
    run(p.parse_args())
