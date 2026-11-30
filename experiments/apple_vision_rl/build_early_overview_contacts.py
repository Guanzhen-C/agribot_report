"""Build early overview supervision from measured contact joins under known camera optics."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .build_projected_contact_views import SCHEMA, decode, projected, sized_rgb
from .continuous_joint_observation import index_frames
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save
from .train_wide_orchard_bridge import STOCK_FOV, WIDE_FOV, stock_to_wide


def output_mark(pixel, hfov):
    if math.isclose(hfov,WIDE_FOV,abs_tol=1.e-8,rel_tol=0.):
        return pixel
    if not math.isclose(hfov,STOCK_FOV,abs_tol=1.e-8,rel_tol=0.):
        raise ValueError("Unsupported original camera geometry")
    ratio = math.tan(STOCK_FOV/2.)/math.tan(WIDE_FOV/2.)
    width,height = round(256*ratio),round(192*ratio)
    return [(256-width)//2+pixel[0]*width/256.,
            (256-height)//2+(pixel[1]-32.)*height/192.]


def wide_witnesses(ledger):
    audit = read(ledger)
    require_hashes(audit["witnesses"])
    observed = {}
    for r in audit["runs"]:
        path = Path(r["proof"])
        if r["scope"]=="wide_full_task":
            case = read(path)
            require_hashes(case["signed"])
            tape = Path(case["episode"])
            grip = read(tape.parents[1]/"physical_pick.json")["grip"]
        else:
            cases = [c for c in read(path)["cases"] if c["site"]==r["site"]]
            for c in cases:
                tape = Path(c["tape"])
                raw = tape.parents[1]/"stem_trace.jsonl"
                gripped = [f for row in raw.read_text().splitlines()
                           if (f:=json.loads(row))["event"]=="established_grip"]
                if len(gripped)==1:
                    observed[str(tape)] = (round(gripped[0]["sim_s"]*1.e9),path)
            continue
        observed[str(tape)] = (round(grip["sim_s"]*1.e9),path)
    return observed


def pair_candidates(candidate, grip_time):
    previous = -10**20
    used = set()
    for row in sorted(candidate,key=lambda r:r["time_ns"]):
        t = row["time_ns"]
        if t <= grip_time-160_000_000 and t-previous>=900_000_000 and t not in used:
            previous = t
            used.add(t)
            yield row


def build(a):
    originals = read(a.measured)
    require_hashes(originals["inputs"])
    known = {r["tape"]:(r["grip_feedback_ns"],a.measured) for r in originals["rows"]}
    known |= wide_witnesses(a.wide)
    ledger = read(a.manifest)
    dataset = a.manifest.parent
    require_hashes({str(dataset/file):digest for file,digest in ledger["bundles"].items()})
    with np.load(dataset/"actions.npz",allow_pickle=False) as data:
        offsets = data["offsets"]
    file_ids = defaultdict(list)
    for index,r in enumerate(ledger["rows"]):
        if r["tape"] in known and r["stage"] in ("launch","approach","curved_approach") and r["scope"] in (
            "physical_complete","certified_pretransfer_only","wide_full_task","wide_before_transfer"
        ):
            file_ids[r["tape"]].append(r | {"manifest_row":index})
    panels, marks, descriptors = [],[],[]
    pins = fingerprints([a.measured,a.wide,a.manifest,Path(__file__)])
    no_visible = []
    with (dataset/"camera_jpeg.bin").open("rb") as stream:
        fill_views(file_ids,known,offsets,stream,panels,marks,descriptors,pins,no_visible)
    if not panels:
        raise ValueError("No original early overview image has physically witnessed support")
    training = {r["tree"] for r in descriptors if r["role"]=="train"}
    narrow = {r["tree"] for r in descriptors if r["role"]=="train" and not r["genuine_wide"]}
    native_wide = {r["tree"] for r in descriptors if r["genuine_wide"]}
    reserved = sorted(narrow-native_wide,key=lambda i:hashlib.sha256(f"orchard-early-outer-reserve/{i}".encode()).digest())[:6]
    if len(reserved)<4 or len(training-set(reserved))<8:
        raise ValueError(f"Insufficient distinct early-view trees: eligible={len(training)}, reservable={len(reserved)}")
    for r in descriptors:
        if r["tree"] in reserved:
            r["role"] = "test"
    counts = {role:dict(frames=sum(r["role"]==role for r in descriptors),trees=len({
        r["tree"] for r in descriptors if r["role"]==role}),
        true_wide=sum(r["role"]==role and r["genuine_wide"] for r in descriptors)) for role in ("train","validation","test")}
    if any(counts[k]["trees"]<2 for k in ("validation","test")):
        raise ValueError(f"No genuine independent image splits: {counts}")
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    data = a.output/"frames.npz"
    np.savez_compressed(data,views=np.asarray(panels,dtype=np.uint8),pixels=np.asarray(marks,dtype=np.float32),
        tree=np.asarray([r["tree"] for r in descriptors]),role=np.asarray([r["role"] for r in descriptors]))
    save(a.output/"dataset.json",dict(schema=SCHEMA,counts=counts,rows=descriptors,excluded_contacts=no_visible,
        optical_holdout_trees=reserved,inputs=pins|fingerprints([data]),
        scope="Only original early overview RGB. Labels are projections of previously measured physical contact, not inferred sensor packets."))
    print(json.dumps(dict(counts=counts,excluded=len(no_visible))),flush=True)


def fill_views(file_ids,known,offsets,stream,panels,marks,descriptors,pins,no_visible):
    for directory, rows in sorted(file_ids.items()):
        tape = Path(directory)
        grip_time, proof = known[directory]
        mission = tape.parents[1]/"scene/rdk/mission.json"
        sample_log = tape/"samples.jsonl"
        metadata = read(mission)
        lens = metadata.get("research_overview_hfov_rad",STOCK_FOV)
        if rows[0]["scope"].startswith("wide_") != math.isclose(lens,WIDE_FOV,rel_tol=0.,abs_tol=1.e-8):
            raise ValueError("Registered imagery does not match its recorded lens")
        samples = index_frames(sample_log)
        nearest = min(samples,key=lambda n:abs(n-grip_time))
        if abs(nearest-grip_time)>100_000_000 or not 0<=nearest-samples[nearest]["feedback_ns"]<=55_000_000:
            continue
        measured_tcp = np.asarray(samples[nearest]["measured"][:3])
        geometry = np.asarray(metadata["task_overview_pose"])
        contact = Rotation.from_euler("xyz",geometry[3:]).inv().apply(measured_tcp-geometry[:3])
        selected = 0
        for packet in pair_candidates(rows,grip_time):
            stamp = packet["time_ns"]
            row = samples[stamp]
            if not 0<=stamp-row["overview_ns"]<=80_000_000:
                continue
            p = tape/row["overview"]
            start,length = map(int,offsets[packet["manifest_row"],1])
            stream.seek(start)
            if stream.read(length)!=p.read_bytes():
                raise ValueError("The early image does not match its admitted original dataset observation")
            camera = decode(p)
            point = projected(contact,lens,camera)
            if point is None:
                continue
            raw = sized_rgb(camera)
            canvas = raw if math.isclose(lens,WIDE_FOV,rel_tol=0.,abs_tol=1.e-8) else stock_to_wide(raw)
            # The unused wrist slot has no label and is never presented to this image-only learner.
            panels.append(np.stack((np.zeros_like(canvas),canvas)))
            marks.append([[-1.,-1.],output_mark(point,lens)])
            descriptors.append(dict(tree=rows[0]["tree"],site=rows[0]["site"],role=rows[0]["split"],
                tape=directory,stamp_ns=stamp,grip_feedback_ns=nearest,overview=str(p),
                genuine_wide=rows[0]["scope"].startswith("wide_")))
            pins |= fingerprints([sample_log,mission,p,proof])
            selected += 1
            if selected>=5:
                break
        if not selected:
            no_visible.append(rows[0]["site"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("measured","wide","manifest","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    build(p.parse_args())
