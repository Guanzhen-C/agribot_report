"""Compare two signed wrist-conditioned VLA fits on the same held physical packets."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from . import orchard_overview_panorama as optics,probe_held_grasp_timing as grasp
from .build_visible_wrist_approach import metrics
from .continuous_chunk import EXECUTE_STEPS,MAX_CAMERA_AGE_NS,MAX_JOINT_AGE_NS,MAX_STEREO_SKEW_NS
from .continuous_dataset import sha256
from .continuous_joint_observation import JointLayout,TCP_AND_JOINTS
from .fit_continuous_launch_balance import PROMPT
from .paper.approach_capture import fingerprints,require_hashes
from .paper.audit_orchard_approach_progress import registered_point,truth_for
from .paper.joint_stations import read,save
from .wrist_conditioned_native_actor import SCHEMA,WristConditionedNativeVLA


def configurations(a):
    fits={}
    pins=fingerprints([a.before,a.after,a.training,a.urdf,Path(__file__)])
    for name in ("before","after"):
        fit=getattr(a,name)
        document=read(fit)["results"][TCP_AND_JOINTS]
        registration=fit.parent/"protocol.json"
        signed=read(registration)["inputs"]
        if (document.get("wrist_readiness_context")!=SCHEMA or document["mounted_urdf_sha256"]!=sha256(a.urdf)
                or signed.get(str(a.training))!=pins[str(a.training)]):
            raise ValueError("The two fits must share wrist context, exact actuator geometry and tree split")
        fits[name]=Path(document["weights"])
        pins|=signed|{document["weights"]:document["weights_sha256"]}|fingerprints([registration])
    require_hashes(pins)
    return fits,pins


def run_jaw(a):
    configurations(a)
    with patch.object(grasp,"GroundedNativeJointVLA",WristConditionedNativeVLA):
        grasp.run(a)


def held(a,manifest,pins):
    forbidden={r["tree"] for r in manifest["rows"] if r["split"]=="train"}
    batches,xyz,rgb,motor=[],[],[],[]
    for folder in sorted(a.original.iterdir()):
        result=folder/"joint_state_trial.json"
        if not result.is_file():
            continue
        run=read(result)
        site=run["site"]
        trees={r["tree"] for r in manifest["rows"] if r["site"]==site}
        if len(trees)!=1 or forbidden&trees or run["physically_gripped"] or run["physically_broken"]:
            raise ValueError("The camera test must use a separate tree and intact original fruit")
        _,target,origin,truth=truth_for(site,a.witness,a.explicit)
        base=folder/"audit_actual_base_pose.json"
        target=registered_point(target,origin,read(base)["base_in_world"])
        proof=folder/"protocol.json"
        pins.update(truth|run["inputs"]|read(proof)["inputs"]|fingerprints([base,result,proof]))
        groups=defaultdict(list)
        last=-1_000_000_000
        for packet in sorted(folder.glob("chunk_????.npz")):
            with np.load(packet,allow_pickle=False) as data:
                state=np.r_[data["measured"],data["joints"][:6]]
                stamp=int(data["sampled_ns"])
            if stamp-last<1_000_000_000:
                continue
            last=stamp
            distance,angle,inside=metrics(state[:3],Rotation.from_quat(state[3:7]),target)
            if distance<.045:
                continue
            tag="aligned_view" if inside and distance<=.15 else ("outside_view" if not inside else "wide_visible")
            if tag!="wide_visible":
                groups[tag].append((packet,state,stamp,float(distance),float(angle)))
        for kind,numbers in groups.items():
            for i in np.linspace(0,len(numbers)-1,min(14,len(numbers)),dtype=int):
                packet,state,stamp,distance,heading=numbers[i]
                raw=folder/"panorama_sources"/f"{stamp}.npz"
                with np.load(packet,allow_pickle=False) as data,np.load(raw,allow_pickle=False) as cameras:
                    ts=cameras["stamps_ns"]
                    view=np.stack((cameras["wrist"],optics.project({k:cameras[k] for k in optics.CAMERA_YAW})))
                    if (len(ts)!=4 or not np.array_equal(view,data["observations"]) or
                            max(ts)-min(ts)>MAX_STEREO_SKEW_NS or any(not 0<=stamp-t<=MAX_CAMERA_AGE_NS for t in ts)
                            or not 0<=stamp-int(data["joint_ns"])<=MAX_JOINT_AGE_NS):
                        raise ValueError("The evaluated 4-view packet does not match signed physical sensor times")
                pins.update(fingerprints([packet,raw]))
                batches.append(dict(site=site,kind=kind,stamp_ns=stamp,source=str(packet),start_mm=1000.*distance,aim=heading))
                xyz.append(target)
                rgb.append(view)
                motor.append(state)
    if len({r["site"] for r in batches})<2 or len({r["kind"] for r in batches})<2:
        raise ValueError("Require two retained original stops with visible and non-visible observations")
    return batches,np.stack(rgb),np.stack(motor),np.stack(xyz)


@torch.inference_mode()
def evaluate(model,rows,rgb,motor,points):
    outcomes=[]
    for start in range(0,len(rows),4):
        end=min(start+4,len(rows))
        for trial in (0,1,2):
            seed=torch.Generator().manual_seed(56824+start*5+trial)
            forecast=model.predict_native(rgb[start:end],motor[start:end],[PROMPT]*(end-start),generator=seed)
            for i,(_u,q,_k) in enumerate(forecast,start):
                pos,r=model.native.arm.pose(q[EXECUTE_STEPS-1])
                distance,aim,inside=metrics(pos,r,points[i])
                result=rows[i]
                outcomes.append(result|dict(trial=trial,range_gain_mm=result["start_mm"]-1000.*float(distance),
                    visual_heading_gain=float(aim)-result["aim"],endpoint_in_wrist_frustum=bool(inside)))
    groups=defaultdict(list)
    for r in outcomes:
        groups[r["site"],r["kind"]].append(r)
    summary=[dict(site=site,kind=kind,n=len(g),range_gain_mm=float(np.mean([r["range_gain_mm"] for r in g])),
            heading_gain=float(np.mean([r["visual_heading_gain"] for r in g])),
            endpoint_in_frustum=sum(r["endpoint_in_wrist_frustum"] for r in g)) for (site,kind),g in sorted(groups.items())]
    return dict(summary=summary,forecasts=outcomes)


def run_course(a):
    variants,pins=configurations(a)
    manifest=read(a.training)
    rows,images,state,points=held(a,manifest,pins)
    require_hashes(pins)
    actor=WristConditionedNativeVLA(a.device,JointLayout.from_document(manifest["layout"]),a.urdf)
    results={}
    for name,checkpoint in variants.items():
        actor.restore(checkpoint)
        actor.policy.eval()
        results[name]=evaluate(actor,rows,images,state,points)
        print(json.dumps({name:results[name]["summary"]}),flush=True)
    require_hashes(pins)
    save(a.output,dict(outcomes=results,inputs=pins,scope="Retrospective independent physical focus reference is used "
         "for scoring only. No actuation, collision qualification, proof of unobstructed view or successful grasp."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="mode",required=True)
    for mode,add in (("jaw",("held","missed","reference")),("course",("original","witness","explicit"))):
        parser=sub.add_parser(mode)
        for name in ("before","after","training","urdf","output",*add):
            parser.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
        parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
        if mode=="jaw":
            parser.add_argument("--site",required=True)
            parser.add_argument("--tree",type=int,required=True)
    torch.set_num_threads(2)
    a=p.parse_args()
    (run_jaw if a.mode=="jaw" else run_course)(a)
