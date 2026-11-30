"""Append panorama observations only where raw synchronized cameras and carry are witnessed."""

import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from . import orchard_overview_panorama as optics
from .build_coordinate_free_orchard import group, mark_launch
from .continuous_chunk import MAX_CAMERA_AGE_NS,MAX_STEREO_SKEW_NS
from .continuous_dataset import sha256
from .continuous_joint_observation import JointLayout, index_frames, recorded_state
from .fit_continuous_custody_mix import audited_case
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


def packed_rgb(path):
    with Image.open(path) as opened:
        if opened.size!=(640,480):
            raise ValueError("Recorded camera must retain its calibrated native resolution")
        resized = opened.convert("RGB").resize((256,192),Image.Resampling.LANCZOS)
        frame = np.zeros((3,256,256),dtype=np.uint8)
        frame[:,32:224] = np.asarray(resized).transpose(2,0,1)
    return frame


def joined(source,side,t):
    ns = side["stamps_ns"]
    if (side["t_ns"]!=t or set(ns)!={"wrist","wide","left","right"} or
            ns["wrist"]!=source.get("wrist_ns") or ns["wide"]!=source.get("overview_ns") or
            any(type(n) is not int or not 0<=t-n<=MAX_CAMERA_AGE_NS for n in ns.values()) or
            max(ns.values())-min(ns.values())>MAX_STEREO_SKEW_NS):
        return None
    images = side["frames"]
    if images!={k:f"{t}_{k}.jpg" for k in ("left","right")}:
        raise ValueError("Do not substitute unrelated or relabeled camera files")
    return images


def encode(center,left,right):
    rgb = optics.project({a:packed_rgb(p) for a,p in (("center",center),("left",left),("right",right))})
    stream = BytesIO()
    Image.fromarray(rgb.transpose(1,2,0)).save(stream,format="PNG",compress_level=3)
    return stream.getvalue()


def collect(a,doc,layout):
    inventory = {r["site"]:r["tree"] for r in read(a.inventory)["rows"]}
    allowed = {r["tree"] for r in doc["rows"] if r["split"]=="train"}
    withheld = {r["tree"] for r in doc["rows"] if r["split"]!="train"}
    pins = fingerprints([a.baseline/"manifest.json",a.inventory,a.wave/"protocol.json",Path(__file__),
                         Path(optics.__file__)])
    if allowed&withheld:
        raise ValueError("The legacy split must remain tree-disjoint")
    records, summaries = [],[]
    for proof in sorted(a.wave.glob("trials/*/verified_stow_to_tray.json")):
        root = proof.parent
        status = a.wave/"results"/(root.name+".json")
        claim = read(status)
        if claim["exit"] or Path(claim["verified"])!=proof:
            raise ValueError("Need the original positive result of the full custody verifier")
        actual, evidence = audited_case(proof,inventory)
        tree,site = actual["tree"],actual["site"]
        if tree not in allowed or tree in withheld:
            raise ValueError("Independent evaluation trees cannot donate panoramic demonstrations")
        document = read(proof)
        require_hashes(document["signed"])
        tape = Path(document["episode"])
        samples = tape/"samples.jsonl"
        paths = tape/"side_lenses.jsonl"
        mission = root/"scene/rdk/mission.json"
        calibration = read(mission)
        optics.require_mount(calibration["task_overview_pose"])
        angles = calibration["research_overview_yaw_offsets_rad"]
        if (abs(calibration["research_overview_hfov_rad"]-optics.WIDE_FOV)>1.e-8 or
                any(abs(angles[k if k!="center" else "wide"]-v)>1.e-8 for k,v in optics.CAMERA_YAW.items())):
            raise ValueError("The recorded camera extrinsics disagree with the model input")
        sources = index_frames(samples)
        side = index_frames(paths)
        pins |= evidence|fingerprints([proof,status,paths,mission])
        carried = mark_launch([(w,group(w,k)) for k,v in actual["groups"].items() for w in v],True)
        counts = Counter()
        for w,stage in carried:
            tick = w.stamp_ns
            images = joined(sources[tick],side[tick],tick) if tick in side else None
            if images is None:
                continue
            try:
                state = recorded_state(w)
                layout.normalize(state[8:])
            except (KeyError,ValueError):
                continue
            lr = [tape/images[k] for k in ("left","right")]
            if any(str(p) not in document["signed"] for p in w.tracks):
                raise ValueError("The original wrist and overview frames are not signed")
            pins |= fingerprints(lr)
            records.append((dict(site=site,tree=tree,split="train",scope=optics.SCOPE,
                            stage=stage,tape=str(tape),time_ns=tick),state,w.actions,w.tracks,lr))
            counts[stage] += 1
        summaries.append(dict(site=site,tree=tree,recording=str(tape),counts=dict(counts),proof=str(proof)))
    if len({r["tree"] for r,*_ in records})<3 or len(records)<240:
        raise ValueError("Require synchronized actual custody windows from at least three original trees")
    for stage in ("close","carry","open","return"):
        if not any(r["stage"]==stage for r,*_ in records):
            raise ValueError(f"The panorama cohort is missing physical {stage}")
    require_hashes(pins)
    return records,summaries,pins


def build(a):
    manifest = a.baseline/"manifest.json"
    doc = read(manifest)
    require_hashes({str(a.baseline/p):digest for p,digest in doc["bundles"].items()})
    records, summaries, pins = collect(a,doc,JointLayout.from_document(doc["layout"]))
    a.output.mkdir(parents=True,exist_ok=False)
    a_data, bank = a.output/"actions.npz",a.output/"camera_jpeg.bin"
    offsets, previews = [],set()
    with bank.open("xb") as dst, (a.baseline/bank.name).open("rb") as src:
        shutil.copyfileobj(src,dst)
        for row,_,_,(wrist,center),(left,right) in records:
            rgb = encode(center,left,right)
            original = wrist.read_bytes()
            offsets.append([[dst.tell(),len(original)],[dst.tell()+len(original),len(rgb)]])
            dst.write(original)
            dst.write(rgb)
            if row["site"] not in previews:
                (a.output/f"{row['site']}_first_panorama.png").write_bytes(rgb)
                previews.add(row["site"])
    with np.load(a.baseline/a_data.name,allow_pickle=False) as original:
        np.savez_compressed(a_data,state=np.concatenate([original["state"],[s for _,s,*_ in records]]),
            actions=np.concatenate([original["actions"],np.asarray([u for _,_,u,*_ in records],dtype=np.float32)]),
            offsets=np.concatenate([original["offsets"],np.asarray(offsets,dtype=np.int64)]))
    rows = doc["rows"]+[row for row,*_ in records]
    if len({(r["tape"],r["time_ns"]) for r in rows})!=len(rows):
        raise ValueError("Panorama rows duplicate a previous learner window")
    train = [row for row in rows if row["split"]=="train"]
    counts = doc["counts"] | {"train":dict(windows=len(train),trees=len({r["tree"] for r in train}),
        recordings=len({r["tape"] for r in train}),stages=dict(Counter(r["stage"] for r in train)))}
    save(a.output/"manifest.json",doc|dict(rows=rows,counts=counts,overview_panorama=optics.document(),
        bundles={p.name:sha256(p) for p in (bank,a_data)}))
    save(a.output/"panorama_admission.json",dict(inputs=pins,recordings=summaries,windows=len(records),
             trees=len(previews),scope="Real synchronized rays and complete physical teacher custody, not model success."))
    print(json.dumps(dict(panorama_windows=len(records),trees=len(previews),train=len(train))),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline","wave","inventory","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    build(p.parse_args())
