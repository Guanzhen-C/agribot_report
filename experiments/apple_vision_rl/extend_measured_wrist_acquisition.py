"""Add actually executed offscreen-to-wrist transitions to the camera-action corpus."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from . import build_actual_panorama_wrist_handoffs as course, orchard_overview_panorama as optics
from .build_native_joint_labels import valid_fk
from .build_native_pinch_axis_curriculum import contact_pose
from .build_orchard_panorama import joined, packed_rgb
from .build_panorama_visible_contacts import raster, supported
from .build_verified_wrist_panorama_grounding import wrist_pixel
from .continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_CMD_AGE_NS, MAX_GAP_M, MAX_JOINT_AGE_NS, PERIOD_NS, relative_actions
from .continuous_dataset import age_allowed, read_windows, sha256
from .continuous_joint_observation import index_frames, recorded_state
from .native_joint_chunk import NativeChunk
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


OPTICAL = "original-witnessed-offscreen-to-wrist-reacquisition-v1"


def merge_pins(old,new):
    if any(old[k]!=new[k] for k in old.keys()&new.keys()):
        raise ValueError("Camera, arm and custody witnesses refer to different original artifacts")
    old.update(new)


def frames(plant,proof,witness,scene_hash):
    d = read(proof)
    folder,tape = proof.parent,Path(d["episode"])
    if (d["schema"]!="original-physical-open-pinch-pose-correction-v1" or d["complete_route"] or
            len(d["tray_witnesses"])!=5 or witness["schema"]!=OPTICAL or
            min(len(witness[k]) for k in ("outside_ns","inside_ns"))<2 or
            sha256(folder/"scene/vehicle.urdf")!=scene_hash):
        raise ValueError("Deny a different mount or a trial without actual reacquisition and physical custody")
    measured,side = (index_frames(tape/name) for name in ("samples.jsonl","side_lenses.jsonl"))
    witness_paths = [folder/name for name in ("visited_stage.json","joint_pose_correction.json","physical_pick.json")]
    if any(str(p) not in d["signed"] for p in (*witness_paths,tape/"samples.jsonl",tape/"side_lenses.jsonl")):
        raise ValueError("Require original action, camera and physical event provenance")
    ready,turned,grasp = map(read,witness_paths)
    grip = round(grasp["grip"]["sim_s"]*1.e9)
    first,last = witness["ready_ns"],witness["recovered_ns"]
    if (not first==ready["ready_ns"]<last==turned["stamp_ns"]<grip<round(grasp["break_event"]["sim_s"]*1.e9) or
            grasp["site"]!=d["site"] or grasp["grip"]["fruit"]!=grasp["break_event"]["fruit"] or
            not (grasp["break_event"]["left"] and grasp["break_event"]["right"])):
        raise ValueError("Same-fruit physical detachment must follow the measured offscreen intervention")
    point = np.asarray(contact_pose(grip,measured)[:3])
    pano_pixel = raster(point-np.asarray(optics.MOUNT[:3]))
    previous = {k:-10**12 for k in ("measured_acquisition","measured_hold_and_approach")}
    for w in read_windows(tape,HORIZON)[0]:
        t,u = w.stamp_ns,w.stamp_ns+EXECUTE_STEPS*PERIOD_NS
        if not first<=t<u<grip or t not in side or u not in side:
            continue
        now,after = measured[t],measured[u]
        initial = recorded_state(w)
        soon = np.asarray(after["measured"])
        if (min(initial[7],soon[7])<.82*MAX_GAP_M or not age_allowed(after,"feedback_ns",MAX_JOINT_AGE_NS) or
                not np.allclose(initial,np.r_[now["measured"],now["measured_joints"][:6]],rtol=0.,atol=1.e-7)):
            continue
        near_lenses,far_lenses = joined(now,side[t],t),joined(after,side[u],u)
        if near_lenses is None or far_lenses is None:
            continue
        before,in_view = wrist_pixel(initial[:8],point),wrist_pixel(soon,point)
        if in_view is None or (before is None and u>last+1_000_000_000):
            continue
        wrist,front = w.tracks
        end_wrist = tape/after["wrist"]
        cameras = dict(center=front,left=tape/near_lenses["left"],right=tape/near_lenses["right"])
        if any(str(p) not in d["signed"] for p in (wrist,end_wrist,*cameras.values())):
            continue
        wrist_rgb = packed_rgb(wrist)
        panorama = optics.project({k:packed_rgb(p) for k,p in cameras.items()})
        kind = course.verdict(initial,soon,before is not None and supported(wrist_rgb,before),
                    supported(packed_rgb(end_wrist),in_view),supported(panorama,pano_pixel),point)
        if kind is None or t-previous[kind]<2*PERIOD_NS or (kind=="measured_acquisition" and before is not None):
            continue
        future = [measured[t+k*PERIOD_NS] for k in range(1,HORIZON+1)]
        motors = np.asarray([r["command_joints"] for r in future])
        goals = np.asarray([r["target"] for r in future])
        gaps = motors[:,6:].sum(axis=1)
        if (not np.allclose(relative_actions(initial[:8],goals),w.actions,rtol=0.,atol=1.e-7) or
                any(not age_allowed(r,"command_ns",MAX_CMD_AGE_NS) for r in future) or
                not valid_fk(plant.arm,initial[8:],initial[:8]) or not valid_fk(plant.arm,after["measured_joints"][:6],soon) or
                any(not valid_fk(plant.arm,q[:6],r) or abs(g-r[7])>1.e-7 for q,r,g in zip(motors,goals,gaps,strict=True))):
            raise ValueError("Published and measured trajectories must follow the same optical window")
        if (gaps[:EXECUTE_STEPS].min()<.82*MAX_GAP_M or np.max(abs(motors[:,6]-motors[:,7]))>.0005 or
                np.max(abs(motors[EXECUTE_STEPS-1,:6]-after["measured_joints"][:6]))>.05):
            continue
        motors[:,6:] = .5*gaps[:,None]
        try:
            native = plant.encode(initial[8:],motors)
        except ValueError:
            continue
        previous[kind] = t
        yield dict(site=d["site"],tree=d["tree"],kind=kind,recording=str(tape),stamp_ns=t,after_ns=u,
                   point_for_training_score_only=point.tolist(),proof=str(proof)),np.stack([wrist_rgb,panorama]),initial,native


def run(a):
    old, index, m = map(read,(a.base,a.archives,a.manifest))
    if (index["schema"]!="original-training-optical-reacquisition-archives-v1" or old["schema"]!=course.SCHEMA or
            m["overview_panorama"]!=optics.document()):
        raise ValueError("Only the frozen optics and original wrist-action dataset can be extended")
    pins = fingerprints([a.base,a.archives,a.manifest,a.urdf,Path(__file__)])
    for d in (old,index):
        merge_pins(pins,d["inputs"])
    allowed = {(r["site"],r["tree"]) for r in m["rows"] if r["split"]=="train"}
    held = {r["tree"] for r in m["rows"] if r["split"]!="train"}
    plant = NativeChunk(a.urdf)
    src = [(Path(e["source"]),e["frames"]) for e in index["accepted"]]
    for proof in a.additional or []:
        src.append((proof,read(proof)["wrist_reacquisition"]))
    for proof,_ in src:
        d = read(proof)
        if d["tree"] in held or (d["site"],d["tree"]) not in allowed:
            raise ValueError("Reject every source on an independent test tree")
        merge_pins(pins,d["signed"])
        merge_pins(pins,fingerprints([proof]))
    require_hashes(pins)
    keys = {(r["recording"],r["stamp_ns"]) for r in old["rows"]}
    add = []
    for proof,witness in src:
        for row,x,s,y in frames(plant,proof,witness,pins[str(a.urdf)]):
            key = (row["recording"],row["stamp_ns"])
            if key not in keys:
                add.append((row,x,s,y))
                keys.add(key)
    new = Counter(r[0]["tree"] for r in add if r[0]["kind"]=="measured_acquisition")
    print(f"New physically measured camera acquisition windows by tree: {dict(new)}",flush=True)
    if sum(new.values())<4 or len(new)<2:
        raise ValueError("Not enough new actual offscreen-to-wrist acquisition prefixes")
    rows,x,s,y = zip(*add,strict=True)
    result = [*old["rows"],*rows]
    counts = {k:Counter(r["tree"] for r in result if r["kind"]==k) for k in {r["kind"] for r in result}}
    if counts["measured_acquisition"].keys()!=counts["measured_hold_and_approach"].keys():
        raise ValueError("Each tree must include both acquisition and retaining the target in view")
    a.output.mkdir(parents=True,exist_ok=False)
    out = a.output/"expanded_native_camera_handoffs.npz"
    with np.load(old["arrays"],allow_pickle=False) as archive:
        np.savez_compressed(out,**{k:np.concatenate((archive[k],v)) for k,v in (("images",x),("state",s),("actions",y))})
    save(a.output/"dataset.json",dict(schema=course.SCHEMA,arrays=str(out),frames=len(result),rows=result,
        by_kind=counts,inputs=pins|fingerprints([out]),actual_additions=len(rows),added_acquisition=new,
        scope="Actual optical and actuator observations; known geometry is used offline only, never given to the actor."))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base","archives","manifest","urdf","output","additional"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k!="additional",
                       action="append" if k=="additional" else "store")
    run(p.parse_args())
