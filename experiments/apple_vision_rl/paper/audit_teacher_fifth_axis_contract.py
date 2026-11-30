"""Replay witnessed fifth-axis teacher labels through the native mechanical compiler."""

import argparse
from collections import Counter
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from ..continuous_joint_observation import index_frames
from ..export_physical_axis_recovery import SCHEMA
from ..native_joint_chunk import NativeChunk
from ..native_joint_policy_wire import cert_solver, check_certificate
from ..parked_scene import FINGERS, JOINTS
from ..probe_held_fifth_axis_reserve import AXIS, compile_timed_prefix, guard, measured_feedback
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


def run(a):
    data = read(a.dataset)
    source = Path(data["arrays"])
    inputs = fingerprints([a.dataset,a.urdf,Path(__file__)])
    if (data["schema"]!=SCHEMA or data["joint"]!=AXIS+1 or str(source) not in data["inputs"] or
            inputs[str(a.urdf)]!=data["inputs"].get(str(a.urdf))):
        raise ValueError("Require the actual signed fifth-axis examples with their installed arm")
    inputs |= data["inputs"]
    require_hashes(inputs)
    plant = NativeChunk(a.urdf)
    joints = {j.get("name"):j.find("limit") for j in ET.parse(a.urdf).getroot().findall("joint")}
    bounds = [np.asarray([float(joints[n].get(k)) for n in JOINTS+FINGERS]) for k in ("lower","upper","velocity")]
    tape,out,counts = {},[],{}
    with np.load(source,allow_pickle=False) as z:
        times = np.asarray([r["time_ns"] for r in data["rows"]])
        for t,r,s,label in zip(times,data["rows"],z["state"],z["actions"],strict=True):
            path = Path(r["trace"])
            if str(path) not in inputs:
                raise ValueError("A witnessed recovery cannot refer to an unsigned trace")
            if path not in tape:
                proof = read(path)
                raw = Path(proof["episode"])/"samples.jsonl"
                if str(raw) not in inputs or inputs[str(raw)]!=proof["signed"].get(str(raw)):
                    raise ValueError("Require the already signed encoder observations")
                tape[path] = index_frames(raw)
            e = tape[path][int(t)]
            q = np.asarray(e["measured_joints"])
            if not np.allclose(np.r_[e["measured"],q[:6]],s,rtol=0.,atol=1.e-7):
                raise ValueError("Each target command must start at its original actuator measurement")
            command,raw,_ = plant.decode(s,label)
            check_certificate(plant,s,command,raw)
            row = dict(site=r["site"],tree=r["tree"],time_ns=int(t),evidence=str(path))
            summary = counts.setdefault(r["tree"],Counter())
            summary["samples"]+=1
            try:
                compiled = compile_timed_prefix(s[:8],command,int(t),int(t),measured_feedback(q,*bounds[:2]),*bounds,
                                               cert_solver(s[:8],command,raw),lambda _:True,plant.arm.pose)
            except ValueError as e:
                row.update(compile_refusal=str(e))
            else:
                row |= guard(q,compiled,bounds)
                summary["mechanically_timed"]+=1
                summary["inward_after_guard"]+=int(row["admitted"] and row["requested_inward"])
                summary["full_four_with_inward"]+=int(row["admitted"] and row["requested_inward"] and row["timed_segments"]==4)
            out.append(row)
    require_hashes(inputs)
    save(a.output,dict(rows=out,trees=counts,inputs=inputs,scope="Actual teaching actions checked using the same native "
        "rate, joint, and Cartesian corridor as rollout. No new collision certificate; no model behavior or actuation inferred."))
    print(json.dumps(counts),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset","urdf","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    run(p.parse_args())
