"""Isolate the wrist image in the complete native VLA's closure forecast, offline only."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .build_paired_grasp_timing import match,open_candidate
from .continuous_chunk import EXECUTE_STEPS
from .continuous_dataset import sha256
from .continuous_joint_observation import JointLayout,TCP_AND_JOINTS
from .fit_continuous_launch_balance import PROMPT
from .grounded_native_joint_actor import GroundedNativeJointVLA,SCHEMA
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save
from .project_verified_jaw_closure import strong_closing


def register(path):
    doc,arrays = path/"dataset.json",path/"observed_prefixes.npz"
    held = read(doc)
    if held["schema"]!="held-measured-panorama-approach-only-v1" or str(arrays) not in held["inputs"]:
        raise ValueError("Expected untouched, physically evidenced wrist images")
    with np.load(arrays,allow_pickle=False) as f:
        views,state,actions=f["views"],f["state"],f["actions"]
    rows=held["rows"]
    ticks=np.array([r["time_ns"] for r in rows],dtype=np.int64)
    cases=[]
    for tree in held["trees"]:
        close=[i for i,r in enumerate(rows) if r["tree"]==tree and r["stage"]=="close" and
               strong_closing(state[i,7],actions[i,:,6])]
        earlier=[i for i,r in enumerate(rows) if r["tree"]==tree and r["stage"]=="approach" and
                 open_candidate(state[i],actions[i])]
        pool=[x for x in match(close,earlier,state,ticks) if x["kind"]=="near"]
        if not pool:
            continue
        found=min(pool,key=lambda x:(x["separation_m"],x["rotation_rad"],x["ready"]))
        cases.append(found|dict(tree=tree,site=rows[found["ready"]]["site"],
                     ready_ns=int(ticks[found["ready"]]),earlier_ns=int(ticks[found["earlier"]])))
    if len(cases)<3:
        raise ValueError("Require matched natural pre-grip images across three unseen trees")
    return cases,views,state,held["inputs"]|fingerprints([doc,arrays,Path(__file__)])


@torch.inference_mode()
def compare(model,cases,frames,state):
    observations,poses,rows=[],[],[]
    for case in cases:
        for key in ("ready","earlier"):
            actual=case[key]
            for view in ("ready","earlier"):
                optical=frames[actual].copy()
                optical[0]=frames[case[view],0]
                observations.append(optical)
                poses.append(state[actual])
                rows.append(dict(tree=case["tree"],measured_pose=key,wrist_rgb=view))
    x,s=np.stack(observations),np.stack(poses)
    statements=[]
    # Four matched pose/image conditions per physical tree share exactly the same noise.
    for i in range(0,len(x),4):
        for j in range(5):
            rng=torch.Generator().manual_seed(54733+i*7+j)
            sample=torch.randn((1,model.policy.config.chunk_size,model.policy.config.max_action_dim),generator=rng)
            noise=sample.expand(4,-1,-1).contiguous().to(model.actor.device)
            data=model.batch(x[i:i+4],s[i:i+4],[PROMPT]*4)
            with model.condition(x[i:i+4]),model.actor.autocast():
                native=model.policy.predict_action_chunk(data,noise=noise).float().cpu().numpy()
            actions=[model.native.decode(p,z) for p,z in zip(s[i:i+4],native,strict=True)]
            for k,((command,*_),row) in enumerate(zip(actions,rows[i:i+4],strict=True),i):
                gap=float(command[:EXECUTE_STEPS,6].min())
                statements.append(row|dict(noise=j,minimum_gap_mm=gap*1000.,
                    clear_close=bool(strong_closing(s[k,7],command[:,6]))))
    differences=[]
    for number in range(0,len(statements),4):
        actual,earlier,ready,not_yet=statements[number:number+4]
        differences.append(dict(tree=actual["tree"],noise=actual["noise"],
            at_ready_pose_mm=earlier["minimum_gap_mm"]-actual["minimum_gap_mm"],
            at_earlier_pose_mm=not_yet["minimum_gap_mm"]-ready["minimum_gap_mm"],
            same_ready_view_pose_effect_mm=ready["minimum_gap_mm"]-actual["minimum_gap_mm"]))
    return dict(packets=statements,pairs=differences,summary={key:float(np.mean([r[key] for r in differences]))
        for key in ("at_ready_pose_mm","at_earlier_pose_mm","same_ready_view_pose_effect_mm")})


def run(a):
    cases,x,s,pins=register(a.held)
    training=read(a.training)
    if {c["tree"] for c in cases}.intersection(r["tree"] for r in training["rows"] if r["split"]=="train"):
        raise ValueError("Do not read measured test motion into supervision")
    pins |= fingerprints([a.training,a.urdf,*a.fit])
    weights=[]
    for p in a.fit:
        model=read(p)["results"][TCP_AND_JOINTS]
        provenance=read(p.parent/"protocol.json")["inputs"]
        if (model["image_only_context"]!=SCHEMA or model["mounted_urdf_sha256"]!=sha256(a.urdf) or
                provenance.get(str(a.training))!=pins[str(a.training)]):
            raise ValueError("Policy evidence must match identical input calibration and training split")
        pins |= provenance|{model["weights"]:model["weights_sha256"]}|fingerprints([p.parent/"protocol.json"])
        weights.append(Path(model["weights"]))
    require_hashes(pins)
    actor=GroundedNativeJointVLA(a.device,JointLayout.from_document(training["layout"]),a.urdf)
    output={}
    for p,path in zip(a.fit,weights,strict=True):
        actor.restore(path)
        actor.policy.eval()
        output[p.parent.name]=compare(actor,cases,x,s)
        print(json.dumps({p.parent.name:output[p.parent.name]["summary"]}),flush=True)
    require_hashes(pins)
    save(a.output,dict(cases=cases,models=output,inputs=pins,scope="Wrist exchanges are diagnostic-only; "
         "some image and joint combinations could not occur physically. No actuator commanded."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("held","training","urdf","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--fit",action="append",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    torch.set_num_threads(2)
    run(p.parse_args())
