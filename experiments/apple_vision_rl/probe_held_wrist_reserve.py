"""Compare native wrist behavior on identical unused route observations; no actuation."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import orchard_overview_panorama as optics
from .continuous_chunk import EXECUTE_STEPS,MAX_CAMERA_AGE_NS,MAX_JOINT_AGE_NS,MAX_STEREO_SKEW_NS
from .continuous_dataset import sha256
from .continuous_joint_observation import JointLayout,TCP_AND_JOINTS
from .fit_continuous_launch_balance import PROMPT
from .grounded_native_joint_actor import GroundedNativeJointVLA,SCHEMA
from .native_joint_policy_wire import check_certificate
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save


def packets(run,site,batches,layout):
    route = run/"verified_route_vla.json"
    folder = run/"episodes"/site
    terminal = folder/"route_stop_result.json"
    receipt = read(terminal)
    finished = read(route)
    if not receipt["issued_chunks"] or site not in finished["requested_sites"] or finished["route_vla_pass"]:
        raise ValueError("Require a completed holdout recording which actually reached the wrist limit")
    inputs = finished["inputs"]|fingerprints([route,terminal])
    frames,states,clearance = [],[],[]
    for n in batches:
        path = folder/f"chunk_{n:04d}.npz"
        with np.load(path,allow_pickle=False) as previous:
            stamp = int(previous["sampled_ns"])
            raw = folder/"panorama_sources"/f"{stamp}.npz"
            with np.load(raw,allow_pickle=False) as original:
                ns = original["stamps_ns"]
                images = np.stack((original["wrist"],optics.project({k:original[k] for k in optics.CAMERA_YAW})))
                if (not np.array_equal(images,previous["observations"]) or len(ns)!=4 or
                        any(not 0<=stamp-v<=MAX_CAMERA_AGE_NS for v in ns) or
                        max(ns)-min(ns)>MAX_STEREO_SKEW_NS or
                        not 0<=stamp-int(previous["joint_ns"])<=MAX_JOINT_AGE_NS or
                        previous["camera_ns"].tolist()!=[int(ns[0]),int(min(ns[1:]))]):
                    raise ValueError("The actual held observations must reproduce all four raw image sources")
                q = np.r_[previous["measured"],previous["joints"][:6]]
                room = min(q[13]-layout.lower[5],layout.upper[5]-q[13])
                if not .015 <= room <= .15:
                    raise ValueError("Require a held observation from within the verified wrist band")
                frames.append(images)
                states.append(q)
                clearance.append(float(room))
        inputs |= fingerprints([path,raw])
    return np.stack(frames),np.stack(states),clearance,inputs


def scores(results,room):
    values = np.asarray(results)
    active = values[:,:,:EXECUTE_STEPS]
    return dict(evaluations=len(active)*active.shape[1],
        first_step_reserve=int(np.count_nonzero(active[:,:,0]>=.020)),
        first_step_inward=int(np.count_nonzero(active[:,:,0]>=np.asarray(room)[:,None]+.002)),
        all_four_keep_reserve=int(np.count_nonzero(active.min(axis=2)>=.020)),
        four_step_inward=int(np.count_nonzero(active[:,:,-1]>=np.asarray(room)[:,None]+.002)),
        per_observation_safest_first_rad=active[:,:,0].max(axis=1).tolist())


@torch.inference_mode()
def compare(actor,frames,state):
    room = [[] for _ in state]
    for seed in (53512,53513,53514,53515,53516,53517,53518,53519):
        generator = torch.Generator().manual_seed(seed)
        predictions = actor.predict_native(frames,state,[PROMPT]*len(state),generator=generator)
        for i,((action,path,_contracted),q) in enumerate(zip(predictions,state,strict=True)):
            joints = check_certificate(actor.native,q,action,path)
            low,high = actor.native.arm.lower[5],actor.native.arm.upper[5]
            room[i].append(np.minimum(joints[:,5]-low,high-joints[:,5]).tolist())
    return room


def run(a):
    doc = read(a.training)
    training = {r["site"] for r in doc["rows"] if r["split"]=="train"}
    held_trees = {r["tree"] for r in doc["rows"] if r["site"]==a.site}
    if (a.site in training or not held_trees or
            held_trees.intersection(r["tree"] for r in doc["rows"] if r["split"]=="train")):
        raise ValueError("No held route scene or tree can supervise this policy")
    layout = JointLayout.from_document(doc["layout"])
    x,s,room,pins = packets(a.route,a.site,a.batch,layout)
    pins |= fingerprints([a.training,a.urdf,a.before,a.after,Path(__file__)])
    checkpoint = []
    for fit in (a.before,a.after):
        params = read(fit)["results"][TCP_AND_JOINTS]
        proof = fit.parent/"protocol.json"
        cfg = read(proof)["inputs"]
        if (params["mounted_urdf_sha256"]!=sha256(a.urdf) or params.get("image_only_context")!=SCHEMA or
                cfg.get(str(a.training))!=pins[str(a.training)]):
            raise ValueError("Assay policies must match the same real scene and split")
        pins |= cfg|{params["weights"]:params["weights_sha256"]}|fingerprints([proof])
        checkpoint.append(Path(params["weights"]))
    require_hashes(pins)
    actor = GroundedNativeJointVLA(a.device,layout,a.urdf)
    all_results = {}
    for k,weights in zip(("before","after"),checkpoint,strict=True):
        actor.restore(weights)
        actor.policy.eval()
        raw = compare(actor,x,s)
        all_results[k] = dict(metrics=scores(raw,room),reserve_rad=raw)
    require_hashes(pins)
    save(a.output,dict(site=a.site,decision_batches=a.batch,start_reserve_rad=room,outcomes=all_results,inputs=pins,
         scope="Open-loop model output against the original mounted arm. This is not a collision or harvest proof."))
    print(json.dumps({k:v["metrics"] for k,v in all_results.items()}),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("route","training","urdf","before","after","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--site",default="background_140")
    p.add_argument("--batch",type=int,nargs="+",default=[36,37,38,39,40])
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    torch.set_num_threads(2)
    run(p.parse_args())
