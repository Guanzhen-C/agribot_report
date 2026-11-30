"""Collect verified original-orchard wrist reacquisition before a full training pick."""

import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .. import orchard_overview_panorama as optics
from ..continuous_chunk import MAX_CAMERA_AGE_NS,MAX_JOINT_AGE_NS,MAX_STEREO_SKEW_NS
from ..continuous_dataset import age_allowed
from ..continuous_joint_observation import index_frames
from ..parked_scene import CAMERA,TCP,WRIST_FOV,wrist_orientation_in_shell
from . import collect_pinch_pose_variants as base
from .approach_capture import fingerprints
from .joint_stations import read


SCHEMA = "original-witnessed-offscreen-to-wrist-reacquisition-v1"
PROFILES = ((0,52.),(1,52.),(0,44.),(1,44.),(0,36.),(1,36.),(0,28.),(1,28.))


def contact_point(grip,tape):
    measured = [v for t,v in tape.items() if 0<=grip-t<=125_000_000 and age_allowed(v,"feedback_ns",MAX_JOINT_AGE_NS)]
    if not measured:
        raise ValueError("No measured arm feedback immediately before the same-fruit grip")
    return np.asarray(max(measured,key=lambda r:r["feedback_ns"])["measured"][:3])


def wrist_pixel(pose,point):
    r = Rotation.from_quat(pose[3:7])
    p = (r*wrist_orientation_in_shell()).inv().apply(point-pose[:3]-r.apply(CAMERA-TCP))
    if p[0]<=.02:
        return None
    u,v = 127.5-(128./np.tan(.5*WRIST_FOV))*p[1:]/p[0]
    return (u,v) if 7.<=u<249. and 39.<=v<217. else None


def panorama_pixel(point):
    x,y,z = point-np.asarray(optics.MOUNT[:3])
    a = math.degrees(math.remainder(math.atan2(y,x)-optics.MOUNT[-1],math.tau))
    e = math.degrees(math.atan2(z,math.hypot(x,y)))
    xmin,xmax = optics.HORIZONTAL
    ymin,ymax = optics.VERTICAL
    return (xmax-a)*256./(xmax-xmin)-.5,(ymax-e)*256./(ymax-ymin)-.5


def support(rgb,pixel):
    u,v = pixel
    if not (7.<=u<249. and 7.<=v<249.):
        return False
    u,v = round(u),round(v)
    r,g,b = rgb[:,v-7:v+8,u-7:u+8].astype(np.float32)
    red = ((r>=10.)&(r>=1.6*g+4.)&(r>=1.22*b+4.)).sum()
    neutral = ((r+g+b>=560.)&(np.maximum(r,np.maximum(b,g))-np.minimum(r,np.minimum(b,g))<22.)).mean()
    return red>=4 and neutral<.45


def packed(path):
    with Image.open(path) as source:
        if source.size!=(640,480):
            raise ValueError("The recorded camera does not retain the original calibrated resolution")
        rgb = source.convert("RGB").resize((256,192),Image.Resampling.LANCZOS)
        canvas = np.zeros((3,256,256),dtype=np.uint8)
        canvas[:,32:224] = np.asarray(rgb).transpose(2,0,1)
    return canvas


def no_contact_before(path,end_ns):
    count = 0
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if round(row["sim_s"]*1.e9)>end_ns:
                break
            count += 1
            for p,q,*_ in row["contacts"]:
                if any("::manipulator_" in a and (b.endswith(("::fruit_body","::grasp_stem")) or
                       "orchard_geometry::" in b) for a,b in ((p,q),(q,p))):
                    raise ValueError("The reacquisition must be completed before branch or fruit contact")
    if count<10:
        raise ValueError("No complete actual pre-contact collision observations")


def alternatives(arm, seed, preferred, point):
    p, R = arm.pose(seed)
    if wrist_pixel(np.r_[p,R.as_quat()],point) is None:
        return []
    result = []
    for axis, turn in PROFILES:
        for sign in (preferred,-preferred):
            displacement = R.apply([sign*.009,0.,0.])
            r = np.zeros(3)
            r[axis] = np.deg2rad(sign*turn)
            wanted = R*Rotation.from_rotvec(r)
            try:
                q = arm.solve(p+displacement,wanted,seed)
            except (RuntimeError,ValueError):
                continue
            center, attitude = arm.pose(q)
            if (np.min(np.r_[q-arm.lower,arm.upper-q])<.035 or np.max(abs(q-seed))>1.7 or
                    np.linalg.norm(center-p-displacement)>.001 or (wanted.inv()*attitude).magnitude()>.013 or
                    wrist_pixel(np.r_[center,attitude.as_quat()],point) is not None):
                continue
            result.append(dict(axis=axis,turn_deg=sign*turn,offset_m=sign*.009,joints=q.tolist()))
    return result


def register(a):
    source,save = base.held.enrolled,base.save
    data = {}

    def original(spec):
        spec.distance = .105
        witness = read(spec.witness)
        tape = spec.witness.parent/"continuous"/witness["site"]/"samples.jsonl"
        point = contact_point(round(witness["grip"]["sim_s"]*1.e9),index_frames(tape))
        seed = source(spec)
        data[tuple(seed["joints"][:6])] = point
        return seed

    def turn(arm,seed,preferred):
        return alternatives(arm,seed,preferred,data[tuple(seed)])

    def sealed(path,doc):
        if path.name=="protocol.json":
            doc |= dict(reacquisition=SCHEMA,inputs=doc["inputs"]|fingerprints([Path(__file__)]),
                        scope="Offline original camera look-away starts. Geometry only chooses teaching poses; "
                              "the measured optical and custody verification still has to pass.")
        return save(path,doc)

    with (patch.object(base.held,"enrolled",original),patch.object(base,"alternatives",turn),
          patch.object(base,"save",sealed)):
        base.register(a)


def view_witness(folder, proof):
    original = Path(proof["episode"])
    stream, side = original/"samples.jsonl",original/"side_lenses.jsonl"
    ready, end, pick = (read(folder/name) for name in
                       ("visited_stage.json","joint_pose_correction.json","physical_pick.json"))
    tape, lateral = map(index_frames,(stream,side))
    grip = round(pick["grip"]["sim_s"]*1.e9)
    start_ns, end_ns = ready["ready_ns"],end["stamp_ns"]
    point = contact_point(grip,tape)
    pixel = panorama_pixel(point)
    contact = folder/"native_gripper_contact.jsonl"
    no_contact_before(contact,end_ns)
    exits, entries, frames = [],[],[]
    for stamp, row in sorted(tape.items()):
        before = start_ns<=stamp<=start_ns+550_000_000
        after = end_ns<=stamp<=min(grip-200_000_000,end_ns+1_000_000_000)
        if (not (before or after) or stamp not in lateral or not age_allowed(row,"feedback_ns",MAX_JOINT_AGE_NS) or
                row["measured"][7]<.015):
            continue
        raw = lateral[stamp]
        times = raw["stamps_ns"]
        if (set(times)!={"wrist","wide","left","right"} or times["wrist"]!=row["wrist_ns"] or
                times["wide"]!=row["overview_ns"] or max(times.values())-min(times.values())>MAX_STEREO_SKEW_NS or
                any(type(t) is not int or not 0<=stamp-t<=MAX_CAMERA_AGE_NS for t in times.values())):
            continue
        pair = raw["frames"]
        if pair!={k:f"{stamp}_{k}.jpg" for k in ("left","right")}:
            raise ValueError("The original synchronized side exposures may not be relabeled")
        wr,center = (original/row[k] for k in ("wrist","overview"))
        lenses = dict(center=center,left=original/pair["left"],right=original/pair["right"])
        if any(str(f) not in proof["signed"] for f in (wr,*lenses.values())):
            raise ValueError("The wrist reacquisition must be witnessed in the actual signed image pairs")
        pano = optics.project({k:packed(v) for k,v in lenses.items()})
        if not support(pano,pixel):
            continue
        wrist = wrist_pixel(np.asarray(row["measured"]),point)
        if before and wrist is None:
            exits.append(stamp)
        elif after and wrist is not None and support(packed(wr),wrist):
            entries.append(stamp)
        else:
            continue
        frames.extend((wr,*lenses.values()))
    if min(len(exits),len(entries))<2:
        raise ValueError(f"Insufficient actual wrist-out/wrist-in optical support: {len(exits)}/{len(entries)}")
    evidence = dict(schema=SCHEMA,outside_ns=exits,inside_ns=entries,ready_ns=start_ns,recovered_ns=end_ns)
    return evidence,fingerprints([Path(__file__),stream,side,contact,*frames])


def worker(a):
    if read(a.root/"protocol.json").get("reacquisition")!=SCHEMA:
        raise ValueError("Use the exact enrolled training-only wrist acquisition course")
    original = base.visited.verify

    def verify(folder,trial):
        proof = original(folder,trial)
        evidence,pins = view_witness(folder,proof)
        return proof|dict(wrist_reacquisition=evidence,signed=proof["signed"]|pins)

    with patch.object(base.visited,"verify",verify):
        base.worker(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","worker","campaign"))
    for k in ("root","teacher","manifest","observer"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    p.add_argument("--site",action="append",default=[])
    p.add_argument("--key")
    a = p.parse_args()
    if a.mode=="campaign":
        with patch.object(base,"__spec__",__spec__):
            base.campaign(a)
    else:
        dict(register=register,worker=worker)[a.mode](a)
