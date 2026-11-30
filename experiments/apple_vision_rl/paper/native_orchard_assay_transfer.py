"""Execute an original full route selected by matched stationary checks."""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import native_orchard_direction_budget as direction
from . import native_orchard_identity_transfer as identity
from . import native_orchard_park_assay as parks
from . import native_orchard_transfer as native
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "original-orchard-checked-park-full-route-v160"


def validate(assay):
    allow, register = assay/"verified_park_assay.json", assay/"protocol.json"
    proof, spec = read(allow), read(register)
    if proof["schema"] != parks.SCHEMA or spec["schema"] != parks.SCHEMA or not proof["certified"]:
        raise ValueError("Obtain successful joint optical and planning checks before driving")
    require_hashes(proof["inputs"])
    selection = proof["certified"][0]
    signed = next(r for r in spec["rows"] if r["rank"] == selection["rank"])
    row = next(r for r in proof["attempts"] if r["rank"] == selection["rank"])
    if (selection["case"] != signed["case"] or row["case"] != signed["case"] or
            row["profile"] != signed["profile"] or not row["certified"] or len(row["probes"]) != 2):
        raise ValueError("The selected case was not qualified on both registered profiles")
    source = Path(spec["source"])
    for i,entry in enumerate(row["probes"]):
        path = assay/"stations"/f"{selection['case']['id']}_{i}"
        if (read(path/"result.json") != entry or entry["status"] != "qualified" or entry["profile"] != i or
                entry["requested"] != signed["profile"][i]):
            raise ValueError("Mismatched stopped-pose qualification")
        native.check_clone(source,path/"scene")
        witness = read(path/"time_witness.json")
        observation = read(path/"fruit_observation.json")
        h = read(path/"harvest.json")
        motion = native.event(h["events"],"native_stationary_pregrasp_chain_checked",model=selection["case"]["target"])
        if not motion["checked_from_end_of_planned_pregrasp"] or min(motion["pregrasp_points"],motion["advance_points"]) < 2:
            raise ValueError("Missing original MoveIt pregrasp and advance qualification")
        with np.load(path/"mounted.npz",allow_pickle=False) as frame:
            if (int(frame["stamp_ns"]) != witness["frame_sim_ns"] or
                    frame["camera_in_world"].tolist() != witness["after_base"] or
                    observation["base_in_world"] != witness["after_base"] or
                    not parks.image_matches_station(witness,witness["before_base"],witness["after_base"])):
                raise ValueError("Pose did not match the live RGB-D certificate")
        identity.confirm_selection(entry["case"],entry["choices"],"SELECT_"+entry["case"]["side"].upper())
        if h["harvested"] or any(e["event"] in ("stem_contacts_confirmed","fruit_deposited") for e in h["events"]):
            raise ValueError("Do not count a physical result in a parked planning screen")
    return spec, selection, row["probes"], proof["inputs"] | fingerprints([allow,register,Path(__file__)])


def recorded_pose_gap(live, archived):
    a,b = Rotation.from_quat(live[3:]), Rotation.from_quat(archived[3:])
    return dict(position_m=math.dist(live[:3],archived[:3]),angle_rad=float((a.inv()*b).magnitude()))


def transfer(assay, out):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY")) != ("94","1"):
        raise RuntimeError("Original driving only runs in private loopback domain 94")
    spec,selection,probes,inputs = validate(assay)
    out.mkdir(parents=True,exist_ok=False)
    plan = out/"protocol.json"
    save(plan,dict(schema=SCHEMA,selection=selection,assay=str(assay),inputs=inputs,
                   scope="First already qualified ranked stop; original full route, identical frozen VLA and "
                         "unchanged runtime planning guards. No replay of a parked solution."))
    fresh = out/"mobile"
    try:
        identity.run(Path(spec["survey"]),fresh,selection["rank"])
    except Exception:
        if not (fresh/"failure.json").is_file():
            raise
    if read(fresh/"protocol.json")["case"] != selection["case"]:
        raise ValueError("Different fruit or halt dispatched from the qualified stop")
    done = fresh/"verified_heldout_fruit.json"
    trial = fresh/"episode/trial"
    mission,harvest = [read(trial/n) if (trial/n).is_file() else None for n in ("mission.json","harvest.json")]
    confirmed = harvest and any(r["event"]=="native_heldout_identity_confirmed" for r in harvest["events"])
    actual = direction.stopped_base(trial,harvest["events"]) if confirmed else None
    audit = read(done) if done.is_file() else None
    failure = fresh/"failure.json"
    files = [plan,done,failure,trial/"mission.json",trial/"harvest.json",trial/"nav_truth.jsonl"]
    verdict = dict(schema=SCHEMA, case=selection["case"], passed=bool(audit and audit["passed"]),
                   status=mission["status"] if mission else "startup_veto",
                   failure=read(failure)["failure"] if failure.is_file() else None,
                   actual_halt=actual, parked_gaps=[recorded_pose_gap(actual,p["measured_base"]) for p in probes] if actual else [],
                   loaded_distance_m=audit["loaded_travel_m"] if audit else None,
                   video=audit["video"] if audit else None,
                   inputs=inputs | fingerprints([p for p in files if p.is_file()]),
                   scope="Independent mobile execution at a development-selected station for one original fruit "
                         "unlabeled in the frozen adapter. Not a success-rate or a learned policy comparison.")
    save(out/"verified_assay_transfer.json",verdict)
    print(json.dumps({k:v for k,v in verdict.items() if k!="inputs"}),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assay",type=lambda s:Path(s).resolve(),required=True)
    parser.add_argument("--output",type=lambda s:Path(s).resolve(),required=True)
    args = parser.parse_args()
    transfer(args.assay,args.output)
