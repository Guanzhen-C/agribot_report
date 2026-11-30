"""Build image-only contact supervision on actual panorama pixels and disjoint whole trees."""

import argparse
from collections import Counter
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from . import orchard_overview_panorama as optics
from .build_orchard_panorama import packed_rgb
from .continuous_joint_observation import index_frames
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read,save

SCHEMA = "original-panorama-physical-contact-supervision-v1"
MONITOR = {"background_314","background_883"}


def raster(ray):
    a = math.atan2(ray[1],ray[0])-optics.MOUNT[-1]
    a = math.degrees(math.remainder(a,math.tau))
    e = math.degrees(math.atan2(ray[2],math.hypot(ray[0],ray[1])))
    xmin,xmax = optics.HORIZONTAL
    ymin,ymax = optics.VERTICAL
    return [(xmax-a)/(xmax-xmin)*256.-.5,(ymax-e)/(ymax-ymin)*256.-.5]


def local_pixel(tcp,original,current):
    q,p = [np.asarray(x,dtype=float) for x in (original,current)]
    global_contact = q[:3]+Rotation.from_quat(q[3:]).apply(tcp)
    shifted = Rotation.from_quat(p[3:]).inv().apply(global_contact-p[:3])
    return raster(shifted-np.asarray(optics.MOUNT[:3]))


def supported(image,pixel):
    u,v = pixel
    if not (7<=u<249 and 7<=v<249):
        return False
    r,g,b = image[:,round(v)-7:round(v)+8,round(u)-7:round(u)+8].astype(np.float32)
    red = ((r>=10.)&(r>=1.6*g+4.)&(r>=1.22*b+4.)).sum()
    neutral = ((r+g+b>=560.)&(np.maximum(r,np.maximum(b,g))-np.minimum(r,np.minimum(b,g))<22.)).mean()
    return red>=4 and neutral<.45


def build(a):
    manifest = read(a.data/"manifest.json")
    if manifest["overview_panorama"]!=optics.document():
        raise ValueError("Physical panoramic rays do not match the trained observation convention")
    require_hashes({str(a.data/name):digest for name,digest in manifest["bundles"].items()})
    train_trees = {r["tree"] for r in manifest["rows"] if r["split"]=="train"}
    witness = {r["site"]:r for r in read(a.survey/"protocol.json")["cases"]}
    pins = fingerprints([a.survey/"protocol.json",a.data/"manifest.json",Path(__file__),Path(optics.__file__)])
    frames,marks,rows,excluded = [],[],[],[]

    def admit(image,mark,case,role,source):
        if not supported(image,mark):
            excluded.append(dict(site=case["site"],source=source,pixel=mark))
            return
        if (role=="train")!=(case["tree"] in train_trees):
            raise ValueError("The optical and action partitions disagree")
        frames.append(image)
        marks.append(mark)
        rows.append(dict(site=case["site"],tree=case["tree"],role=role,source=source))

    for f in sorted(a.optical.glob("*/vision.json")):
        info = read(f)
        case = witness[info["site"]]
        directions = info["directions"]
        if (case["tree"]!=info["tree"] or not any(d["status"]=="supported" for k,d in directions.items() if k!="stock")):
            continue
        require_hashes(info["inputs"]|case["evidence"])
        truth, = (Path(p) for p in case["evidence"] if Path(p).name=="physical_pick.json")
        old_pose = read(truth)["base_in_world"]
        contact = case["runs"][0]["grip_witness"]["xyz_m"]
        mark = local_pixel(contact,old_pose,directions["wide"]["actual_base"])
        files = {k: f.parent/(("wide" if k=="center" else k)+".png") for k in optics.CAMERA_YAW}
        photo = optics.project({k:packed_rgb(v) for k,v in files.items()})
        role = "train" if case["split"]=="train" else ("validation" if case["site"] in MONITOR else "test")
        admit(photo,mark,case,role,str(f))
        pins |= fingerprints([f,truth,*files.values()])
    verified = read(a.data/"panorama_admission.json")
    require_hashes(verified["inputs"])
    with np.load(a.data/"actions.npz",allow_pickle=False) as nums,(a.data/"camera_jpeg.bin").open("rb") as bank:
        for rec in verified["recordings"]:
            proof = Path(rec["proof"])
            case = read(proof)
            tape = Path(case["episode"])
            raw = read(proof.parent/"physical_pick.json")
            grip = round(raw["grip"]["sim_s"]*1.e9)
            track = index_frames(tape/"samples.jsonl")
            anchors = [r for n,r in track.items() if 0<=grip-n<=125_000_000 and 0<=n-r["feedback_ns"]<=55_000_000]
            if not anchors:
                continue
            mark = local_pixel(max(anchors,key=lambda d:d["feedback_ns"])["measured"][:3],
                               raw["base_in_world"],raw["base_in_world"])
            take = [i for i,r in enumerate(manifest["rows"]) if r["tape"]==str(tape) and r["scope"]==optics.SCOPE
                    and r["split"]=="train" and grip-r["time_ns"]>600_000_000
                    and r["stage"] in ("launch","approach","curved_approach")]
            for i in np.linspace(0,len(take)-1,min(22,len(take)),dtype=int):
                idx = take[i]
                start,length = map(int,nums["offsets"][idx,1])
                bank.seek(start)
                with Image.open(BytesIO(bank.read(length))) as rgb:
                    photo = np.asarray(rgb.convert("RGB")).transpose(2,0,1)
                admit(photo,mark,case,"train",f"panorama_window:{idx}")
            pins |= fingerprints([proof,tape/"samples.jsonl"])
    counts = {role:dict(trees=len({r["tree"] for r in rows if r["role"]==role}),
                         images=sum(r["role"]==role for r in rows)) for role in ("train","validation","test")}
    if counts["train"]["trees"]<7 or counts["validation"]["trees"]<2 or counts["test"]["trees"]<3:
        raise ValueError(f"Too few visibly witnessed independent scenes: {counts}")
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    file = a.output/"frames.npz"
    np.savez_compressed(file,rgb=np.asarray(frames,dtype=np.uint8),position=np.asarray(marks,dtype=np.float32))
    save(a.output/"dataset.json",dict(schema=SCHEMA,counts=counts,rows=rows,excluded=excluded,
        inputs=pins|fingerprints([file,a.data/"panorama_admission.json"]),
        scope="Measured contact annotations withheld from runtime. Raw camera rays only. Not a target detector success claim."))
    print(json.dumps(dict(counts=counts,excluded=dict(Counter(r["site"] for r in excluded)))),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("optical","survey","data","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    build(p.parse_args())
