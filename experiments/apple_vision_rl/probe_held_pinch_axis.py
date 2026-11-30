"""Measure jaw-line correction on unchanged RGB/joint packets from held orchard runs."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from . import probe_visual_course_held as same
from .build_native_pinch_axis_curriculum import axes,contact_pose
from .continuous_chunk import EXECUTE_STEPS,MAX_GAP_M
from .continuous_joint_observation import JointLayout,index_frames
from .fit_continuous_launch_balance import PROMPT
from .paper.approach_capture import fingerprints,require_hashes
from .paper.audit_orchard_approach_progress import truth_for
from .paper.joint_stations import read,save
from .wrist_conditioned_native_actor import WristConditionedNativeVLA


def references(a,rows,state,pins):
    registry={}
    result,attitudes=[],[]
    for row,observed in zip(rows,state,strict=True):
        site=row["site"]
        if site not in registry:
            _,_target,old_base,signed=truth_for(site,a.witness,a.explicit)
            record,=(Path(p) for p in signed if Path(p).name=="physical_pick.json")
            tape=record.parent/"continuous"/site/"samples.jsonl"
            current=Path(row["source"]).parent/"audit_actual_base_pose.json"
            base=read(current)["base_in_world"]
            stamp=round(read(record)["grip"]["sim_s"]*1.e9)
            tool=contact_pose(stamp,index_frames(tape))
            R=Rotation.from_quat(base[3:]).inv()*Rotation.from_quat(old_base[3:])*Rotation.from_quat(tool[3:7])
            registry[site]=R
            pins.update(signed|fingerprints([record,tape,current]))
        q=registry[site]
        start=axes(Rotation.from_quat(observed[3:7]),q)
        angle="near_misaligned" if row["start_mm"]<=150 and start[0]>=25 else (
              "near_aligned" if row["start_mm"]<=150 else "far")
        result.append(row|dict(axis_group=angle,initial_pinch_deg=float(start[0]),initial_forward_deg=float(start[1])))
        attitudes.append(q)
    if sum(r["axis_group"]=="near_misaligned" for r in result)<2:
        raise ValueError("Use repeated independent frames at observed approach-range wrist misalignment")
    return result,attitudes


@torch.inference_mode()
def evaluate(model,rows,images,states,rotations):
    result=[]
    for start in range(0,len(rows),4):
        end=min(len(rows),start+4)
        for trial in range(3):
            gen=torch.Generator().manual_seed(595230+start*4+trial)
            forecasts=model.predict_native(images[start:end],states[start:end],[PROMPT]*(end-start),generator=gen)
            for i,(actions,q,_) in enumerate(forecasts,start):
                _,R=model.native.arm.pose(q[EXECUTE_STEPS-1])
                pinch,tool=axes(R,rotations[i])
                gap=states[i,7]
                minimum=float(actions[:EXECUTE_STEPS,6].min())
                pronounced=minimum<min(.75*MAX_GAP_M,gap-.001)
                result.append(rows[i]|dict(pinch_improvement_deg=rows[i]["initial_pinch_deg"]-float(pinch),
                    forward_improvement_deg=rows[i]["initial_forward_deg"]-float(tool),
                    marked_close=bool(pronounced),trial=trial))
    groups=defaultdict(list)
    for r in result:
        groups[r["site"],r["axis_group"]].append(r)
    summary=[dict(site=site,group=region,n=len(batch),
                  mean_pinch_gain_deg=float(np.mean([r["pinch_improvement_deg"] for r in batch])),
                  mean_tool_gain_deg=float(np.mean([r["forward_improvement_deg"] for r in batch])),
                  useful_rolls=sum(r["pinch_improvement_deg"]>=3 for r in batch),
                  pronounced_closures=sum(r["marked_close"] for r in batch))
             for (site,region),batch in sorted(groups.items())]
    return dict(summary=summary,forecasts=result)


def run(a):
    weights,pins=same.configurations(a)
    manifest=read(a.training)
    rows,images,states,_=same.held(a,manifest,pins)
    rows,rotations=references(a,rows,states,pins)
    pins.update(fingerprints([Path(__file__)]))
    require_hashes(pins)
    model=WristConditionedNativeVLA(a.device,JointLayout.from_document(manifest["layout"]),a.urdf)
    outcomes={}
    for k,p in weights.items():
        model.restore(p)
        model.policy.eval()
        outcomes[k]=evaluate(model,rows,images,states,rotations)
        print(json.dumps({k:outcomes[k]["summary"]}),flush=True)
    require_hashes(pins)
    save(a.output,dict(outcomes=outcomes,inputs=pins,
        scope="Same 4-camera, measured robot states and initial noise for both weights; no motion or successful contact claimed."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("before","after","training","urdf","original","witness","explicit","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    torch.set_num_threads(2)
    run(p.parse_args())
