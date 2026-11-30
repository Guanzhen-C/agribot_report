"""Score missed and premature closure on independent, unchanged orchard RGB observations."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from . import orchard_overview_panorama as optics
from .build_paired_grasp_timing import open_candidate
from .continuous_chunk import EXECUTE_STEPS,MAX_CAMERA_AGE_NS,MAX_GAP_M,MAX_JOINT_AGE_NS,MAX_STEREO_SKEW_NS
from .continuous_dataset import sha256
from .continuous_joint_observation import JointLayout,TCP_AND_JOINTS
from .fit_continuous_launch_balance import PROMPT
from .grounded_native_joint_actor import GroundedNativeJointVLA,SCHEMA
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save
from .project_verified_jaw_closure import strong_closing


def continued_closing(opening,action):
    return np.min(action[:EXECUTE_STEPS])<min(.75*MAX_GAP_M,opening-.001)


def source_teachers(a,pins):
    doc,array = a.held/"dataset.json",a.held/"observed_prefixes.npz"
    real = read(doc)
    if (real["schema"]!="held-measured-panorama-approach-only-v1" or
            sha256(array)!=real["inputs"].get(str(array))):
        raise ValueError("Require the original reserved real teacher observations")
    rows,images,states = [],[],[]
    with np.load(array,allow_pickle=False) as f:
        ts,xx,ss = f["actions"],f["views"],f["state"]
        for row,x,s,t in zip(real["rows"],xx,ss,ts,strict=True):
            if row["stage"]=="close" and strong_closing(s[7],t[:,6]):
                state = "ready"
            elif row["stage"]=="approach" and open_candidate(s,t):
                state = "approach"
            else:
                continue
            rows.append(row|dict(group=state))
            images.append(x)
            states.append(s)
    pins.update(real["inputs"]|fingerprints([doc,array]))
    return rows,images,states


def premature(a,pins,rows,images,states):
    verified,run,site,tree = read(a.reference),a.missed,a.site,a.tree
    case, = (r for r in verified["cases"] if r["site"]==site and r["run"]==str(run))
    if (case["coordinate_registration"]!="independently_measured_base_transformed" or
            case["stem_grip"] or not case["actual_closing_endpoints"] or case["closest_closing_endpoint_mm"]<180.):
        raise ValueError("Use a physically witnessed empty closure away from the original contact region")
    result = read(run/"joint_state_trial.json")
    if result["site"]!=site or result["physically_gripped"] or result["physically_broken"]:
        raise ValueError("An actually held fruit is not a negative example")
    found = 0
    last = 0
    pins.update(case["inputs"]|result["inputs"]|fingerprints([a.reference,run/"joint_state_trial.json"]))
    for file in sorted(run.glob("chunk_????.json")):
        command = read(file)
        if not command["issued"]:
            continue
        issued = np.array(command["actions"])[:len(command["execution"]["segments"]),6]
        packet = file.with_suffix(".npz")
        if str(packet) not in case["inputs"] or str(file) not in case["inputs"]:
            raise ValueError("An off-target example must have been included in the original outcome audit")
        with np.load(packet,allow_pickle=False) as f:
            stamp = int(f["sampled_ns"])
            state = np.r_[f["measured"],f["joints"][:6]]
            if stamp-last<550_000_000 or not continued_closing(state[7],issued):
                continue
            raw = run/"panorama_sources"/f"{stamp}.npz"
            with np.load(raw,allow_pickle=False) as original:
                ts = original["stamps_ns"]
                x = np.stack((original["wrist"],optics.project({k:original[k] for k in optics.CAMERA_YAW})))
                if (len(ts)!=4 or not np.array_equal(x,f["observations"]) or
                        any(not 0<=stamp-t<=MAX_CAMERA_AGE_NS for t in ts) or max(ts)-min(ts)>MAX_STEREO_SKEW_NS or
                        not 0<=stamp-int(f["joint_ns"])<=MAX_JOINT_AGE_NS):
                    raise ValueError("No foreign or stale observation may be used as a negative")
        found += 1
        last = stamp
        rows.append(dict(site=site,tree=tree,group="off_target",time_ns=stamp))
        states.append(state)
        images.append(x)
        pins.update(fingerprints([raw]))
    if found<2:
        raise ValueError("Need at least two actual premature-action contexts")


@torch.inference_mode()
def evaluate(model,rows,images,state):
    data = []
    for start in range(0,len(rows),4):
        end = min(start+4,len(rows))
        for trial in (0,1):
            noise = torch.Generator().manual_seed(54013+start*2+trial)
            x,s = images[start:end],state[start:end]
            predictions = model.predict_native(x,s,[PROMPT]*len(x),generator=noise)
            for i,((act,*_),original,pack) in enumerate(zip(predictions,rows[start:end],s,strict=True),start):
                min_gap = float(act[:EXECUTE_STEPS,6].min())
                test = continued_closing if original["group"]=="off_target" else strong_closing
                data.append(original|dict(row=i,trial=trial,minimum_mm=min_gap*1000.,
                     pronounced_close=bool(test(pack[7],act[:,6]))))
    by_group = defaultdict(list)
    for row in data:
        by_group[row["group"]].append(row)
    return dict(summary={k:dict(n=len(v),pronounced_close=sum(r["pronounced_close"] for r in v),
                   mean_min_gap_mm=float(np.mean([r["minimum_mm"] for r in v]))) for k,v in by_group.items()},details=data)


def run(a):
    pins = fingerprints([a.training,a.urdf,a.before,a.after,Path(__file__)])
    rows,images,states = source_teachers(a,pins)
    premature(a,pins,rows,images,states)
    manifest = read(a.training)
    trees = {r["tree"] for r in manifest["rows"] if r["split"]=="train"}
    sites = {r["site"] for r in manifest["rows"] if r["split"]=="train"}
    if any(r["tree"] in trees or r["site"] in sites for r in rows):
        raise ValueError("Ready and off-target test trees must be excluded from supervision")
    images,states = np.stack(images),np.stack(states)
    variants = {}
    for key,num in (("before",a.before),("after",a.after)):
        path = read(num)["results"][TCP_AND_JOINTS]
        signed = num.parent/"protocol.json"
        training = read(signed)["inputs"]
        if (path["mounted_urdf_sha256"]!=sha256(a.urdf) or path.get("image_only_context")!=SCHEMA or
                training.get(str(a.training))!=pins[str(a.training)]):
            raise ValueError("The compared VLA models must share the verified native configuration")
        pins |= training|{path["weights"]:path["weights_sha256"]}|fingerprints([signed])
        variants[key] = Path(path["weights"])
    require_hashes(pins)
    model = GroundedNativeJointVLA(a.device,JointLayout.from_document(manifest["layout"]),a.urdf)
    outcomes = {}
    for key,path in variants.items():
        model.restore(path)
        model.policy.eval()
        outcomes[key] = evaluate(model,rows,images,states)
        print(json.dumps({key:outcomes[key]["summary"]}),flush=True)
    require_hashes(pins)
    save(a.output,dict(outcomes=outcomes,inputs=pins,
         scope="Identical original sensory packets and noise pairs; no arm actuation or claim of grasp success."))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("held","missed","reference","training","urdf","before","after","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--site",required=True)
    p.add_argument("--tree",required=True,type=int)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    torch.set_num_threads(2)
    run(p.parse_args())
