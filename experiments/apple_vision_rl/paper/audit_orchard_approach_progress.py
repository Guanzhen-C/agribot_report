"""Separate getting near the stem from issuing and realizing a close in original VLA runs."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_chunk import MAX_GAP_M, integrate
from ..continuous_joint_observation import index_frames
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read,save


def truth_for(site,ref,explicit):
    archive = ref/(site+"_witness.json")
    if archive.is_file():
        doc = read(archive)
        require_hashes(doc["evidence"])
        raw, = (Path(f) for f in doc["evidence"] if Path(f).name=="physical_pick.json")
        contact = doc["runs"][0]["grip_witness"]["xyz_m"]
        pose = read(raw)["base_in_world"]
        return doc["park"],contact,pose,fingerprints([archive,raw])
    if explicit and site==read(explicit/"physical_pick.json")["site"]:
        raw,route = (explicit/x for x in ("physical_pick.json","physical_trial_plan.json"))
        pick,plan = read(raw),read(route)
        require_hashes(pick["inputs"]|pick["evidence"]|plan["inputs"])
        tape = explicit/"continuous"/site/"samples.jsonl"
        rows = index_frames(tape)
        grip = round(pick["grip"]["sim_s"]*1.e9)
        causal = [r for t,r in rows.items() if 0<=grip-t<=125_000_000 and
                  0<=t-r["feedback_ns"]<=55_000_000]
        if not causal:
            raise ValueError("Missing measured feedback at independent physical contact")
        strongest = max(causal,key=lambda r:r["feedback_ns"])
        return plan["park"],strongest["measured"][:3],pick["base_in_world"],fingerprints([raw,route,tape])
    return None


def registered_point(contact,older,newer):
    w = np.asarray(older)
    q = np.asarray(newer)
    return Rotation.from_quat(q[3:]).inv().apply(w[:3]+Rotation.from_quat(w[3:]).apply(contact)-q[:3])


def describe(run,truth):
    record,proof = run/"joint_state_trial.json",run/"protocol.json"
    result,config = read(record),read(proof)
    require_hashes(result["inputs"]|config["inputs"])
    park,target,source,signed = truth
    if not np.allclose(park,config["park"],rtol=0.,atol=1.e-6):
        raise ValueError("Independent contact and evaluation cannot be compared in another parked case")
    actual_base = run/"audit_actual_base_pose.json"
    mode = "nominal_park_only"
    if actual_base.is_file():
        target = registered_point(target,source,read(actual_base)["base_in_world"])
        signed |= fingerprints([actual_base])
        mode = "independently_measured_base_transformed"
    target = np.asarray(target)
    observations,closed,searched = [],[],[]
    evidence = [record,proof]
    for packet in sorted(run.glob("chunk_????.npz")):
        path = packet.with_suffix(".json")
        if not path.is_file():
            raise ValueError("Missing the corresponding native VLA candidate receipt")
        command = read(path)
        with np.load(packet,allow_pickle=False) as data:
            m = data["measured"]
            observations.append(m)
        evidence.extend([packet,path])
        if command.get("issued"):
            n = len(command["execution"]["segments"])
            trajectory = integrate(m,np.asarray(command["actions"][:n]))
            selected = trajectory[:,7] < min(.75*MAX_GAP_M,m[7]-.001)
            if np.any(selected):
                closed.extend(float(d) for d in np.linalg.norm(trajectory[selected,:3]-target,axis=1))
            searched.append(dict(prefix_segments=n,measured_gap_m=float(m[7]),
                                 minimum_selected_gap_m=float(trajectory[:,7].min())))
    if not observations:
        raise ValueError("No live RGB/joint snapshots available")
    track = np.stack(observations)
    distance = np.linalg.norm(track[:,:3]-target,axis=1)
    return dict(site=result["site"],coordinate_registration=mode,frames=len(track),issued=len(searched),
        initial_mm=float(distance[0]*1000.),closest_mm=float(distance.min()*1000.),last_mm=float(distance[-1]*1000.),
        measured_min_gap_mm=float(track[:,7].min()*1000.),actual_closing_endpoints=len(closed),
        closest_closing_endpoint_mm=1000.*min(closed) if closed else None,
        requested_min_gap_mm=1000.*min(r["minimum_selected_gap_m"] for r in searched) if searched else None,
        stem_grip=result["physically_gripped"],stow_to_tray=result["closed_loop_complete"],run=str(run),
        inputs=signed|fingerprints(evidence))


def main(a):
    measured = []
    for raw in sorted(a.run.glob("*/joint_state_trial.json")):
        data = read(raw)
        witness = truth_for(data["site"],a.witness,a.explicit)
        if witness is not None:
            measured.append(describe(raw.parent,witness))
    if not measured:
        raise ValueError("No actual native run had an independent physical contact at the same parked stop")
    save(a.output,dict(cases=measured,scope="Retrospective only. The physical grip witness is never passed to the policy. "
                        "Nominal-park distances have an unmeasured registration residual."))
    print(json.dumps([{k:v for k,v in row.items() if k!="inputs"} for row in measured]),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("run","witness","explicit","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=key!="explicit")
    main(p.parse_args())
