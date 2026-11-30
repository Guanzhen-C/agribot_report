"""Verify joint reserve on the arm setpoints actually published during a stock orchard route."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..native_joint_chunk import NativeChunk
from ..native_joint_policy_wire import check_certificate
from .approach_capture import fingerprints,require_hashes
from .continuous_orchard_live import limits
from .joint_stations import read,save
from .limit_guarded_native_vla import RESERVE_RAD,RECOVER_RAD,WATCH_RAD,measure
from .route_vla_stop import recorded_commands,verify_publications


def run(a):
    protocol,outcome,urdf,commands = [a.run/k for k in ("capture_protocol.json","verified_route_vla.json",
        "scene/vehicle.urdf","arm_commands.jsonl")]
    plan,result = read(protocol),read(outcome)
    verify = plan["native_joint_reserve"]
    if [verify[k] for k in ("reserve_rad","recovery_rad","watch_rad")]!=[RESERVE_RAD,RECOVER_RAD,WATCH_RAD]:
        raise ValueError("Archive guard configuration cannot be reinterpreted")
    plant,bounds = NativeChunk(urdf),limits(urdf)
    pins = plan["inputs"]|result["inputs"]|fingerprints([protocol,outcome,urdf,commands,Path(__file__)])
    require_hashes(pins)
    rows,chunks,stops = [],[],[]
    for folder in a.run.glob("episodes/*"):
        status = folder/"route_stop_result.json"
        receipt = read(status)
        stops.append(receipt)
        pins |= fingerprints([status])
        for item in sorted(folder.glob("chunk_????.json")):
            emitted = read(item)
            if not emitted["issued"]:
                continue
            chunks.append(emitted)
            original,raw = item.with_name(item.stem+"_candidates.json"),item.with_suffix(".npz")
            options = read(original)
            selected = options["selected"]
            if (type(selected) is not int or not np.array_equal(emitted["actions"],options["actions_before_dispatch"][selected]) or
                    not any(r["candidate"]==selected and r["collision_queried"] and r["guard_admitted"] for r in options["collision"])):
                raise ValueError("Every observed command must match an unmodified, collision-certified model candidate")
            with np.load(raw,allow_pickle=False) as f:
                joints = np.r_[f["measured"],f["joints"][:6]]
                if int(f["sampled_ns"])!=emitted["stamp_ns"]:
                    raise ValueError("A candidate may only drive its own original observation")
            check_certificate(plant,joints,np.asarray(emitted["actions"]),options["native_joints"][selected])
            issued = emitted["execution"]["native_setpoints"]
            margin = measure(argparse.Namespace(samples=issued),bounds)
            if not margin["guard_admitted"]:
                raise ValueError("Actual arm publication did not maintain or restore the joint reserve")
            rows.append(dict(site=folder.name,chunk=item.stem,selected=selected,model_choice=options["unfiltered_kinematic_choice"],
                             reserve_axes=options["reserve_axes"])|margin)
            pins |= fingerprints([item,original,raw])
    chunks.sort(key=lambda c:c["execution"]["published_ns"])
    if not chunks or verify_publications(chunks,recorded_commands(commands))!=len(rows):
        raise ValueError("An empty run or an actuator publication without paired VLA evidence is not valid")
    stem = a.run/"stem_trace.jsonl"
    events = [json.loads(line) for line in stem.read_text().splitlines()]
    custody = [e for e in events if e["event"] in ("established_grip","break","opened_grip")]
    require_hashes(pins)
    summary = dict(checked_arm_publications=len(rows),waypoints=[r["waypoint"] for r in result["waypoints"]],
                   minimum_issued_clearance_rad=min(min(r["minimum_rad"]) for r in rows),
                   watched_decisions=sum(bool(r["reserve_axes"]) for r in rows),
                   different_from_kinematic_consensus=sum(bool(r["reserve_axes"]) and r["selected"]!=r["model_choice"] for r in rows),
                   verified_sites=result["verified_sites"],full_route_driven=result["full_route_driven"],error=result["error"])
    save(a.output,dict(summary=summary,decisions=rows,stops=stops,stem_custody_events=custody,
         inputs=pins|fingerprints([stem]),scope="Independent archive audit of actual arm publications, not inferred harvest success."))
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("run","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    run(p.parse_args())
