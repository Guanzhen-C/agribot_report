"""Offline-only sensitivity of the unchanged VLA action head to its panorama readout."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from . import orchard_overview_panorama as optics
from .build_panorama_visible_contacts import raster
from .continuous_joint_observation import JointLayout, TCP_AND_JOINTS
from .paper.approach_capture import fingerprints, require_hashes
from .paper.audit_orchard_approach_progress import registered_point
from .paper.joint_stations import read, save
from . import probe_held_sampled_pinch_progress as held
from .wrist_conditioned_native_actor import SCHEMA, WristConditionedNativeVLA


def intervened(feature, pixel, direction):
    if direction not in (-1,1) or feature.ndim!=2 or feature.shape[1]!=5:
        raise ValueError("Only the two original panorama centre channels may be perturbed")
    requested = torch.as_tensor(pixel,device=feature.device,dtype=feature.dtype)/128.-1.
    xy = feature[:,:2]+direction*(requested-feature[:,:2])
    if not bool(torch.isfinite(xy).all()) or bool((xy.abs()>1.).any()):
        raise ValueError("The equal-length negative control must stay in the valid panorama")
    return torch.cat([xy,feature[:,2:]],dim=1)


def compare(results):
    stock = results["original"]["samples"]
    fixed = results["registered_centre"]["samples"]
    opposite = results["opposite_control"]["samples"]
    rows = {}
    for before,new,bad in zip(stock,fixed,opposite,strict=True):
        if any((r["batch"],r["seed"],r["initial"])!=(before["batch"],before["seed"],before["initial"]) for r in (new,bad)):
            raise ValueError("The experiment must be paired by real observation and identical noise")
        baseline = np.asarray(before["prefix"][-1])
        selected, wrong = (baseline-np.asarray(r["prefix"][-1]) for r in (new,bad))
        rows.setdefault(before["batch"],[]).append([selected[0]*1000.,selected[1],wrong[0]*1000.,wrong[1]])
    per_frame = {k:np.median(v,axis=0).tolist() for k,v in rows.items()}
    avg = np.median(list(per_frame.values()),axis=0)
    return dict(frame_median=dict(zip(("correct_distance_mm","correct_axis_deg","wrong_distance_mm","wrong_axis_deg"),
                     avg.tolist(),strict=True)),positive_frames=sum(v[0]>1. for v in per_frame.values()),per_frame=per_frame)


def run(a):
    proof, manifest = map(read,(a.alignment,a.training))
    site,tree,physical = proof["site"],proof["held_tree"],proof["teacher"]
    matches = [r for r in manifest["rows"] if r["tree"]==tree]
    if not any(r["site"]==site for r in matches) or any(r["split"]=="train" for r in matches):
        raise ValueError("The readout intervention is exclusively offline on the unchanged held tree")
    hit, = (r for r in proof["comparisons"] if r["run"]==str(a.route))
    if hit["issued"]<max(held.BATCHES):
        raise ValueError("All fixed archive inputs must precede the actual run terminal")
    folder = a.route/"episodes"/site
    terminal = folder/"route_stop_result.json"
    packed, state, receipts = held.observations(folder)
    base = read(terminal)["parked_base_in_world"]
    point = registered_point(physical["tcp"][:3],physical["base"],base)
    axis = (Rotation.from_quat(base[3:]).inv()*Rotation.from_quat(physical["base"][3:])*
            Rotation.from_quat(physical["tcp"][3:])).apply([0.,1.,0.])
    pixel = raster(point-np.asarray(optics.MOUNT[:3]))
    if not all(7<=p<249 for p in pixel):
        raise ValueError("This case cannot test an in-view panorama centre")
    params = read(a.fit)["results"][TCP_AND_JOINTS]
    cfg = a.fit.parent/"protocol.json"
    input_refs = read(cfg)["inputs"]
    files = fingerprints([a.alignment,a.training,a.urdf,a.fit,cfg,terminal,Path(__file__),Path(held.__file__)])
    if (input_refs.get(str(a.training))!=files[str(a.training)] or params["mounted_urdf_sha256"]!=files[str(a.urdf)]
            or params["wrist_readiness_context"]!=SCHEMA):
        raise ValueError("Do not compare a different training split or a different deployed native arm")
    base_refs = proof["inputs"]|receipts|files
    if any(base_refs[k]!=input_refs[k] for k in base_refs.keys()&input_refs.keys()):
        raise ValueError("Archived evidence disagrees with the actual checkpoint source")
    known = base_refs|input_refs|{params["weights"]:params["weights_sha256"]}
    require_hashes(known)
    actor = WristConditionedNativeVLA("cpu",JointLayout.from_document(manifest["layout"]),a.urdf)
    actor.restore(Path(params["weights"]))
    actor.policy.eval()
    source = actor.image_only.readout
    result = {"original":held.sample(actor,packed,state,point,axis)}
    for label,sign in (("registered_centre",1),("opposite_control",-1)):
        with patch.object(actor.image_only,"readout",lambda logits:intervened(source(logits),pixel,sign)):
            result[label] = held.sample(actor,packed,state,point,axis)
        print(json.dumps({label:result[label]["counts"]}),flush=True)
    effects = compare(result)
    require_hashes(known)
    save(a.output,dict(site=site,held_tree=tree,results=result,effect=effects,inputs=known,
        scope="Read-only paired counterfactual; no ROS, dispatch, route, perception claim or candidate model. "
              "Known geometry is deliberately injected only here to distinguish grounding from action sensitivity."))
    print(json.dumps(dict(original=result["original"]["counts"],effect=effects)),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("alignment","route","training","urdf","fit","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    torch.set_num_threads(2)
    run(p.parse_args())
