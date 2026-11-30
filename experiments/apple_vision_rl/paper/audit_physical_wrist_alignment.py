"""Compare measured live wrist poses with a separately witnessed physical grip."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_joint_observation import index_frames
from ..parked_scene import CAMERA,TCP,WRIST_FOV,wrist_orientation_in_shell
from .approach_capture import fingerprints,require_hashes
from .audit_orchard_approach_progress import registered_point,truth_for
from .joint_stations import read,save


LIMIT=np.tan(WRIST_FOV/2.)*np.array([1.,.75])


def score(track,target,grip):
    wrist=Rotation.from_quat(track[:,3:7])
    forward=np.clip(wrist.apply([0,0,1])@grip.apply([0,0,1]),-1.,1.)
    pinch=np.clip(np.abs(wrist.apply([0,1,0])@grip.apply([0,1,0])),0.,1.)
    xyz=track[:,:3]
    center=xyz+wrist.apply(CAMERA-TCP)
    local=(wrist*wrist_orientation_in_shell()).inv().apply(target-center)
    inside=((local[:,0]>=.02) & (local[:,0]<=3.) &
            np.all(np.abs(local[:,1:])<=local[:,:1]*LIMIT[None,:],axis=1))
    return np.linalg.norm(xyz-target,axis=1),np.degrees(np.arccos(forward)),np.degrees(np.arccos(pinch)),inside


def run(a):
    output=[]
    for execution in sorted(a.run.glob("*/joint_state_trial.json")):
        case=execution.parent
        summary=read(execution)
        site=summary["site"]
        authority=truth_for(site,a.witness,a.explicit)
        if authority is None:
            continue
        park,target,reference_base,inputs=authority
        protocol=case/"protocol.json"
        if not np.allclose(park,read(protocol)["park"],rtol=0.,atol=1.e-6):
            raise ValueError("Require the actual run at the reference base pose")
        physical,=(Path(p) for p in inputs if Path(p).name=="physical_pick.json")
        witness=read(physical)
        trace=physical.parent/"continuous"/site/"samples.jsonl"
        anchor=round(witness["grip"]["sim_s"]*1.e9)
        sample=max((r for t,r in index_frames(trace).items() if 0<=anchor-t<=125_000_000 and
                    0<=t-r["feedback_ns"]<=55_000_000),key=lambda r:r["feedback_ns"])
        if np.linalg.norm(np.asarray(target)-sample["measured"][:3])>.010:
            raise ValueError("The physical pose does not reproduce the independently extracted grip location")
        pose_file=case/"audit_actual_base_pose.json"
        actual=read(pose_file)["base_in_world"]
        target=registered_point(target,reference_base,actual)
        grasp=(Rotation.from_quat(actual[3:]).inv()*Rotation.from_quat(reference_base[3:])*
               Rotation.from_quat(sample["measured"][3:7]))
        frames=sorted(case.glob("chunk_????.npz"))
        current=[]
        for obs in frames:
            with np.load(obs,allow_pickle=False) as p:
                current.append(p["measured"])
        dist,forward,pinch,inside=score(np.stack(current),target,grasp)
        nearest=int(dist.argmin())
        within=dist<=.09
        signed=read(protocol)["inputs"]|summary["inputs"]|inputs|fingerprints([
            protocol,execution,pose_file,trace,Path(__file__),*frames])
        require_hashes(signed)
        output.append(dict(site=site,frames=len(frames),closest_frame=frames[nearest].name,
            closest_mm=float(1000.*dist[nearest]),closest_tool_axis_deg=float(forward[nearest]),
            closest_jaw_axis_deg=float(pinch[nearest]),frames_within_90mm=int(within.sum()),
            frames_within_90mm_point_in_wrist_frustum=int(np.count_nonzero(within&inside)),
            any_frame_point_in_wrist_frustum=int(inside.sum()),inputs=signed))
    if not output:
        raise ValueError("Require independently measured contact and live observation traces")
    save(a.output,dict(cases=output,scope="Read-only geometry check of a historical grip point; "
        "the optical frustum does not prove visibility, lack of occlusion or an inference target."))
    print(json.dumps([{k:v for k,v in r.items() if k!="inputs"} for r in output]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("run","witness","explicit","output"):
        p.add_argument("--"+arg,type=lambda s:Path(s).resolve(),required=True)
    run(p.parse_args())
