"""Compare the effect of real wrist views with the flow sampler's own variability."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from .build_paired_grasp_timing import match,open_candidate
from .continuous_chunk import EXECUTE_STEPS
from .continuous_dataset import sha256
from .continuous_joint_observation import JointLayout,TCP_AND_JOINTS
from .fit_continuous_launch_balance import PROMPT
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save
from .project_verified_jaw_closure import strong_closing
from .wrist_conditioned_native_actor import SCHEMA,WristConditionedNativeVLA


def load_pairs(root,training):
    path,archive=root/"dataset.json",root/"observed_prefixes.npz"
    doc=read(path)
    if doc["schema"]!="held-measured-panorama-approach-only-v1" or doc["inputs"].get(str(archive))!=sha256(archive):
        raise ValueError("This assay requires the already registered raw held camera/arm data")
    pins=doc["inputs"]|fingerprints([path,archive,training,Path(__file__)])
    require_hashes(pins)
    rows=doc["rows"]
    forbidden={r["tree"] for r in read(training)["rows"] if r["split"]=="train"}
    if any(r["tree"] in forbidden for r in rows):
        raise ValueError("A visually controlled holdout may not contain training trees")
    with np.load(archive,allow_pickle=False) as f:
        images,state,action=f["views"],f["state"],f["actions"]
    t=np.array([r["time_ns"] for r in rows],dtype=np.int64)
    candidates=[]
    for tree in doc["trees"]:
        near=[i for i,r in enumerate(rows) if r["tree"]==tree and r["stage"]=="close" and
              strong_closing(state[i,7],action[i,:,6])]
        before=[i for i,r in enumerate(rows) if r["tree"]==tree and r["stage"]=="approach" and
                open_candidate(state[i],action[i])]
        for p in match(near,before,state,t):
            if p["kind"]!="near":
                continue
            j,k=p["ready"],p["earlier"]
            if rows[j]["site"]!=rows[k]["site"]:
                raise ValueError("Swap only the wrist images from the same original fruit and camera")
            candidates.append(p|dict(tree=tree,site=rows[j]["site"],ready_ns=int(t[j]),earlier_ns=int(t[k])))
    if len({p["tree"] for p in candidates})<3:
        raise ValueError("Need three signed independent held trees")
    return candidates,images,state,pins


def conditions(images,state,j,k):
    # The chassis image and measured joint state stay fixed in each two-row arm condition.
    x=images[[j,j,k,k]].copy()
    x[1,0],x[2,0]=images[k,0],images[j,0]
    return x,state[[j,j,k,k]]


@torch.inference_mode()
def sample(model,images,state,pairs,nseeds):
    measurements=[]
    for i,pair in enumerate(pairs):
        rgb,proprio=conditions(images,state,pair["ready"],pair["earlier"])
        batch=model.batch(rgb,proprio,[PROMPT]*4)
        values=[]
        for j in range(nseeds):
            rng=torch.Generator().manual_seed(60336+i*41+j)
            shape=(1,model.policy.config.chunk_size,model.policy.config.max_action_dim)
            noise=torch.randn(shape,generator=rng).repeat(4,1,1).to(model.actor.device)
            with model.condition(rgb),model.actor.autocast():
                proposals=model.policy.predict_action_chunk(batch,noise=noise).float().cpu().numpy()
            commands=[model.native.decode(s,p)[0] for s,p in zip(proprio,proposals,strict=True)]
            widths=np.array([c[:EXECUTE_STEPS,6].min()*1000. for c in commands])
            closure=np.array([strong_closing(s[7],c[:,6]) for s,c in zip(proprio,commands,strict=True)])
            values.append(widths)
            measurements.append(dict(pair=i,tree=pair["tree"],seed=j,min_gap_mm=widths.tolist(),
                strong_close=closure.tolist(),ready_view_effect_mm=float(widths[1]-widths[0]),
                earlier_view_effect_mm=float(widths[3]-widths[2]),fixed_ready_view_state_effect_mm=float(widths[2]-widths[0])))
        baseline=np.stack(values)[:,[0,3]]
        for label in measurements[-nseeds:]:
            label["fixed_input_noise_std_mm"]=float(baseline.std(axis=0,ddof=1).mean())
    keys=("ready_view_effect_mm","earlier_view_effect_mm","fixed_ready_view_state_effect_mm","fixed_input_noise_std_mm")
    by_tree=defaultdict(list)
    for row in measurements:
        by_tree[row["tree"]].append(row)
    reports={str(tree):{k:float(np.mean([r[k] for r in selected])) for k in keys}
             for tree,selected in sorted(by_tree.items())}
    averages={k:float(np.mean([r[k] for r in reports.values()])) for k in keys}
    averages["n"]=len(measurements)
    averages["real_ready_closures"]=sum(r["strong_close"][0] for r in measurements)
    averages["swapped_in_earlier_view_closures"]=sum(r["strong_close"][1] for r in measurements)
    return dict(summary=averages,by_tree=reports,measurements=measurements)


def run(a):
    pairs,rgb,proprio,pins=load_pairs(a.held,a.training)
    pins.update(fingerprints([a.urdf,*a.fit]))
    layout=JointLayout.from_document(read(a.training)["layout"])
    model=WristConditionedNativeVLA(a.device,layout,a.urdf)
    values={}
    for fit in a.fit:
        spec=read(fit.parent/"protocol.json")
        weights=read(fit)["results"][TCP_AND_JOINTS]
        if (weights["wrist_readiness_context"]!=SCHEMA or weights["mounted_urdf_sha256"]!=pins[str(a.urdf)]
                or spec["inputs"].get(str(a.training))!=pins[str(a.training)] or fit.parent.name in values):
            raise ValueError("Do not compare different actuators, camera inputs, or training splits")
        inputs=spec["inputs"]|{weights["weights"]:weights["weights_sha256"]}
        require_hashes(inputs)
        pins.update(inputs|fingerprints([fit.parent/"protocol.json"]))
        model.restore(Path(weights["weights"]))
        model.policy.eval()
        values[fit.parent.name]=sample(model,rgb,proprio,pairs,a.seeds)
        print(json.dumps({fit.parent.name:values[fit.parent.name]["summary"]}),flush=True)
    require_hashes(pins)
    save(a.output,dict(pairs=pairs,models=values,inputs=pins,condition_order=[
        "ready_state_ready_image","ready_state_earlier_image","earlier_state_ready_image","earlier_state_earlier_image"],
        scope="Offline camera/state mismatches are never physically issued. Tree averages are descriptive, not causal field performance."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("held","training","urdf","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--fit",action="append",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--seeds",type=int,choices=(5,8,12),default=8)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    torch.set_num_threads(2)
    run(p.parse_args())
