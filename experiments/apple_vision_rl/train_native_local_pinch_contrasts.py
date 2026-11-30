"""Rehearse the physically staged local pinch correction without changing the VLA ABI."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from . import train_native_pinch_axis_harvest as pinch
from .continuous_chunk import HORIZON
from .export_physical_pinch_corrections import SCHEMA
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read


def register(a,minimum_trees=3):
    doc=read(a.local_pinch)
    manifest=a.data/"manifest.json"
    inputs=doc["inputs"]|fingerprints([a.local_pinch,manifest,a.urdf,Path(__file__)])
    if (doc["schema"]!=SCHEMA or any(doc["inputs"].get(str(p))!=inputs[str(p)] for p in (manifest,a.urdf))):
        raise ValueError("Require training-only measured correction and closure from this exact physical plant")
    require_hashes(inputs)
    data=read(manifest)
    holdout={r["tree"] for r in data["rows"] if r["split"]!="train"}
    allowed={(r["site"],r["tree"]) for r in data["rows"] if r["split"]=="train"}
    with np.load(doc["arrays"],allow_pickle=False) as file:
        views,states,actions=(file[k] for k in ("images","state","actions"))
    n=len(doc["rows"])
    if (views.shape,states.shape,actions.shape)!=((n,2,3,256,256),(n,14),(n,HORIZON,7)):
        raise ValueError("Original image, arm feedback and native action shapes do not match")
    by_phase=defaultdict(lambda:defaultdict(list))
    references=np.zeros((n,3,3),dtype=np.float32)
    for i,r in enumerate(doc["rows"]):
        if r["tree"] in holdout or (r["site"],r["tree"]) not in allowed or r["kind"] not in pinch.GROUPS:
            raise ValueError("Do not use any held tree for a physical pinch correction curriculum")
        by_phase[r["kind"]][r["tree"]].append(i)
        references[i]=Rotation.from_quat(r["reference_rotation_xyzw"]).as_matrix()
    trees=sorted(set(by_phase[pinch.GROUPS[0]])&set(by_phase[pinch.GROUPS[1]]))
    if len(trees)<minimum_trees:
        raise ValueError("Require independently witnessed correction and closure from several trees")
    return views,states,actions,references,by_phase,trees,inputs


def run(a):
    views,q,motion,rot,groups,trees,pins=register(a)
    old,save=pinch.full.wrist_flow,pinch.full.save
    rng=np.random.default_rng(60091)
    steps,active=0,0

    def augmented(model,plant,images,state,text,labels):
        nonlocal steps,active
        base,reserve=old(model,plant,images,state,text,labels)
        steps+=1
        if steps%8!=4:
            return base,reserve
        tree=trees[int(rng.integers(len(trees)))]
        rows=[groups[k][tree] for k in pinch.GROUPS]
        ids=np.array([r[int(rng.integers(len(r)))] for r in rows])
        extra,axis,jaw=pinch.flow(model,plant,views[ids],q[ids],motion[ids],rot[ids])
        active+=1
        if active==1 or active%10==0:
            print(json.dumps(dict(physical_local_step=steps,jaw=float(jaw.detach()),axis=float(axis.detach()))),flush=True)
        return base+.75*extra,reserve

    def signed(path,doc):
        if path.name=="protocol.json":
            doc |= dict(physical_pinch_contrast=SCHEMA,original_physical_correction_trees=trees,
                        inputs=doc["inputs"]|pins,original_online_sensor_contract=True)
        if path.name=="fit.json":
            require_hashes(pins)
            doc["results"][pinch.full.TCP_AND_JOINTS] |= dict(physical_local_pinch_updates=active)
        return save(path,doc)

    with patch.object(pinch.full,"wrist_flow",augmented),patch.object(pinch.full,"save",signed):
        pinch.run(a)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","labels","fit","branch","shift-evidence","urdf","wrist","axis","local-pinch","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--visited",type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--steps",type=int,default=384)
    p.add_argument("--lr",type=float,default=7.e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a=p.parse_args()
    if a.steps<=0 or a.lr<=0.:
        p.error("The physical adaptation schedule must be positive")
    torch.set_num_threads(2)
    run(a)
