"""Pair real observed contact bearings in the native panorama and wrist cameras."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_overview_panorama as optics
from .build_native_pinch_axis_curriculum import contact_pose
from .build_panorama_visible_contacts import raster,supported
from .continuous_joint_observation import index_frames
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save
from .parked_scene import CAMERA,TCP,WRIST_FOV,wrist_orientation_in_shell


SCHEMA = "native-dual-view-physical-contact-ray-v1"


def wrist_pixel(tcp,point):
    attitude = Rotation.from_quat(tcp[3:7])
    origin = tcp[:3]+attitude.apply(CAMERA-TCP)
    v = (attitude*wrist_orientation_in_shell()).inv().apply(point-origin)
    if v[0] <= .02:
        return None
    focal = 128./np.tan(.5*WRIST_FOV)
    xp,yp = 127.5-focal*v[1:]/v[0]
    return [float(xp),float(yp)] if 7. <= xp < 249. and 39. <= yp < 217. else None


def build(a):
    orig = read(a.admission)
    course = Path(orig["dataset"])
    if orig["approved"] is not True or len(orig["trees"]) < 3:
        raise ValueError("Require complete observed arm custody on multiple training trees")
    doc = read(course)
    raw = Path(doc["arrays"])
    inputs = orig["inputs"] | doc["inputs"] | fingerprints([a.admission,course,a.manifest,Path(__file__)])
    require_hashes(inputs)
    manifest = read(a.manifest)
    if manifest["overview_panorama"] != optics.document():
        raise ValueError("Panorama projection must match the deployed camera convention")
    permitted = {(r["tree"],r["site"]) for r in manifest["rows"] if r["split"]=="train"}
    banned = {r["tree"] for r in manifest["rows"] if r["split"]!="train"}
    by_episode = {}
    for i,r in enumerate(doc["rows"]):
        if (r["tree"],r["site"]) not in permitted or r["tree"] in banned:
            raise ValueError("Do not use any independent test tree for visual grounding")
        if r["stage"]=="approach_recovery":
            by_episode.setdefault(r["proof"],[]).append(i)
    with np.load(raw,allow_pickle=False) as f:
        images,measured = f["images"],f["state"]
    selected,marks,valid,targets,rows,unused = [],[],[],[],[],Counter()
    for key,ids in sorted(by_episode.items()):
        proof = read(Path(key))
        physical = Path(key).parent/"physical_pick.json"
        contact = read(physical)
        if proof["tree"] in banned or len(proof["tray_witnesses"])<5 or contact["site"] != proof["site"]:
            raise ValueError("A visual anchor still needs a verified same-fruit physical record")
        tape = Path(proof["episode"])/"samples.jsonl"
        inputs |= fingerprints([physical,tape])
        if any(inputs[k]!=proof["signed"][k] for k in inputs.keys() & proof["signed"].keys()):
            raise ValueError("The recorded contact point changed")
        inputs |= proof["signed"]
        ts = round(contact["grip"]["sim_s"]*1.e9)
        point = np.asarray(contact_pose(ts,index_frames(tape))[:3],dtype=np.float64)
        pano = raster(point-np.asarray(optics.MOUNT[:3]))
        candidates = []
        for i in ids:
            wrist = wrist_pixel(measured[i,:8],point)
            support = (supported(images[i,1],pano), wrist is not None and supported(images[i,0],wrist))
            if any(support):
                candidates.append((i, support, wrist))
            else:
                unused[proof["site"]]+=1
        for q in np.linspace(0,len(candidates)-1,min(30,len(candidates)),dtype=int):
            i,support,wrist = candidates[q]
            selected.append(i)
            valid.append(support)
            marks.append((pano if support[0] else (-1.,-1.),wrist if support[1] else (-1.,-1.)))
            targets.append(point.tolist())
            rows.append({k:doc["rows"][i][k] for k in ("tree","site","time_ns","proof")})
    supported_views = np.asarray(valid,dtype=bool)
    if (len({r["tree"] for r in rows})<2 or len(rows)<25 or not supported_views.any(axis=0).all()):
        raise ValueError("Too few independent visual anchors to supervise dual camera reasoning")
    require_hashes(inputs)
    a.output.mkdir(parents=True,exist_ok=False)
    out = a.output/"paired_observations.npz"
    np.savez_compressed(out,images=images[selected],state=measured[selected],
                        panorama_wrist_pixel=np.asarray(marks,dtype=np.float32),supported=supported_views,
                        measured_contact_only_for_supervision=np.asarray(targets,dtype=np.float32))
    counts = dict(frames=len(rows),trees=sorted({r["tree"] for r in rows}),
                  panorama=int(supported_views[:,0].sum()),wrist=int(supported_views[:,1].sum()),
                  jointly_supported=int(supported_views.all(axis=1).sum()))
    save(a.output/"dataset.json",dict(schema=SCHEMA,rows=rows,counts=counts,rejected=dict(unused),arrays=str(out),
        inputs=inputs|fingerprints([out]),scope="Physical contact is a supervision label only. "
        "Color corroboration and projection do not prove unoccluded visibility. No input to inference was modified."))
    print(json.dumps(counts),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("admission","manifest","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    build(p.parse_args())
