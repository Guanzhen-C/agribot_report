"""Export measured directional progress from initially far, offscreen wrist observations."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_overview_panorama as optics
from .build_native_joint_labels import valid_fk
from .build_native_pinch_axis_curriculum import contact_pose
from .build_orchard_panorama import joined, packed_rgb
from .build_panorama_visible_contacts import raster, supported
from .build_verified_wrist_panorama_grounding import wrist_pixel
from .continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_CMD_AGE_NS, MAX_GAP_M, MAX_JOINT_AGE_NS, PERIOD_NS, relative_actions
from .continuous_dataset import age_allowed, read_windows, sha256
from .continuous_joint_observation import index_frames, recorded_state
from .extend_measured_wrist_acquisition import merge_pins
from .native_joint_chunk import NativeChunk
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save
from .parked_scene import CAMERA, TCP, wrist_orientation_in_shell


SCHEMA = "original-physical-far-wrist-turn-train-only-v1"
VISITED = "original-vla-visited-full-teacher-harvest-v1"


def ray(pose,point):
    r = Rotation.from_quat(pose[3:7])
    v = (r*wrist_orientation_in_shell()).inv().apply(point-pose[:3]-r.apply(CAMERA-TCP))
    if np.linalg.norm(v)<1.e-6:
        raise ValueError("No meaningful measured wrist direction with the target at the camera")
    return v/np.linalg.norm(v)


def separation(bearing):
    return float(np.degrees(np.arctan2(np.linalg.norm(bearing[1:]),bearing[0])))


def windows(plant,proof,document):
    folder,tape = proof.parent,Path(document["episode"])
    hashes = document["signed"]
    raw = [tape/"samples.jsonl",tape/"side_lenses.jsonl",folder/"physical_pick.json",folder/"visited_stage.json"]
    if any(str(p) not in hashes for p in raw):
        raise ValueError("A far wrist prefix must come from an independently signed original observation")
    samples,lenses = map(index_frames,raw[:2])
    pick,stage = map(read,raw[2:])
    grip = round(pick["grip"]["sim_s"]*1.e9)
    if (not stage["ready_ns"]<grip<round(pick["break_event"]["sim_s"]*1.e9) or
            pick["site"]!=document["site"] or pick["grip"]["fruit"]!=pick["break_event"]["fruit"] or
            not (pick["break_event"]["left"] and pick["break_event"]["right"])):
        raise ValueError("Bearing evidence must lead to actual opposed grip and same-fruit separation")
    point = np.asarray(contact_pose(grip,samples)[:3])
    pixel = raster(point-np.asarray(optics.MOUNT[:3]))
    candidate,seen = [],[]
    for w in read_windows(tape,HORIZON)[0]:
        stamp = w.stamp_ns
        after = stamp+EXECUTE_STEPS*PERIOD_NS
        if not stage["ready_ns"]<=stamp<after<grip or stamp not in lenses:
            continue
        row = samples[stamp]
        end = samples[after]
        initial = recorded_state(w)
        final = np.asarray(end["measured"])
        if min(initial[7],final[7])<.82*MAX_GAP_M or not age_allowed(end,"feedback_ns",MAX_JOINT_AGE_NS):
            continue
        pair = joined(row,lenses[stamp],stamp)
        if pair is None:
            continue
        wrist,center = w.tracks
        cameras = dict(center=center,left=tape/pair["left"],right=tape/pair["right"])
        if any(str(f) not in hashes for f in (wrist,*cameras.values())):
            continue
        wpx = wrist_pixel(initial[:8],point)
        if wpx is not None:
            if supported(packed_rgb(wrist),wpx):
                seen.append(stamp)
            continue
        start_ray,measured_ray = ray(initial[:8],point),ray(final,point)
        begin,finish = separation(start_ray),separation(measured_ray)
        d = float(np.linalg.norm(initial[:3]-point))
        if not (.18<=d<=.65 and begin>=60. and begin-finish>=.8):
            continue
        img = optics.project({k:packed_rgb(f) for k,f in cameras.items()})
        if not supported(img,pixel):
            continue
        future = [samples[stamp+k*PERIOD_NS] for k in range(1,HORIZON+1)]
        motor = np.asarray([r["command_joints"] for r in future])
        target = np.asarray([r["target"] for r in future])
        width = motor[:,6:].sum(1)
        if (not np.allclose(relative_actions(initial[:8],target),w.actions,rtol=0.,atol=1.e-7) or
                not valid_fk(plant.arm,initial[8:],initial[:8]) or
                not valid_fk(plant.arm,end["measured_joints"][:6],final) or
                any(not age_allowed(r,"command_ns",MAX_CMD_AGE_NS) for r in future) or
                any(not valid_fk(plant.arm,q[:6],r) or abs(g-r[7])>1.e-7 for q,r,g in zip(motor,target,width,strict=True))):
            raise ValueError("Expected measured native trajectory and original expressed motor targets")
        if (width[:EXECUTE_STEPS].min()<.82*MAX_GAP_M or np.max(abs(motor[:,6]-motor[:,7]))>.0005 or
                np.max(abs(motor[EXECUTE_STEPS-1,:6]-end["measured_joints"][:6]))>.05):
            continue
        motor[:,6:] = width[:,None]*.5
        try:
            control = plant.encode(initial[8:],motor)
        except ValueError:
            continue
        candidate.append((dict(tree=document["tree"],site=document["site"],proof=str(proof),recording=str(tape),
                  stamp_ns=stamp,after_ns=after,start_angle=begin,after_angle=finish,distance_m=d),
                  np.stack([packed_rgb(wrist),img]),initial,control,point,start_ray,measured_ray))
    for row,*data in candidate:
        if sum(row["after_ns"]<=t for t in seen)>=2:
            row["next_wrist_support_ns"] = min(t for t in seen if row["after_ns"]<=t)
            yield row,*data


def run(a):
    manifest = read(a.manifest)
    if manifest["overview_panorama"]!=optics.document():
        raise ValueError("Require the exact original fixed three-camera panorama")
    allowed = {(r["site"],r["tree"]) for r in manifest["rows"] if r["split"]=="train"}
    held = {r["tree"] for r in manifest["rows"] if r["split"]!="train"}
    pins = fingerprints([a.manifest,a.urdf,Path(__file__),Path(optics.__file__)])
    plant = NativeChunk(a.urdf)
    roots = sorted(set(a.proof))
    entries,seen = [],set()
    for proof in roots:
        d = read(proof)
        if (d["schema"]!=VISITED or d["complete_route"] or d["tree"] in held or (d["site"],d["tree"]) not in allowed or
                len(d["tray_witnesses"])!=5 or sha256(proof.parent/"scene/vehicle.urdf")!=pins[str(a.urdf)] or
                d["from_archive"] not in d["signed"]):
            raise ValueError("Only original training trees with observed starts and full physical custody")
        merge_pins(pins,d["signed"])
        merge_pins(pins,fingerprints([proof]))
        for row,*arrays in windows(plant,proof,d):
            key = (row["recording"],row["stamp_ns"])
            if key not in seen:
                entries.append((row,*arrays))
                seen.add(key)
    counts = Counter(row[0]["tree"] for row in entries)
    total = len(entries)
    print(json.dumps(dict(windows=total,by_tree=counts,over_ninety=sum(r[0]["start_angle"]>=90. for r in entries))),flush=True)
    if sum(v>=3 for v in counts.values())<4 or total<24:
        raise ValueError("No stable far-wrist motion corpus across independent original training trees")
    require_hashes(pins)
    rows,x,s,y,p,b,e = zip(*entries,strict=True)
    a.output.mkdir(parents=True,exist_ok=False)
    arrays = a.output/"far_wrist_motor_prefixes.npz"
    np.savez_compressed(arrays,images=x,state=s,actions=y,reference_points=p,start_ray=b,measured_after_ray=e)
    save(a.output/"dataset.json",dict(schema=SCHEMA,arrays=str(arrays),rows=rows,by_tree=counts,
        inputs=pins|fingerprints([arrays]),scope="Same-fruit recovery from real original pose and actuation. "
              "Known rays and target coordinates only supervise training and are NEVER actor inputs."))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","urdf","proof","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True,action="append" if k=="proof" else "store")
    run(p.parse_args())
