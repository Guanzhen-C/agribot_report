"""Export raw optical parallax and well-defined offscreen negatives, not synthetic labels."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np

from . import orchard_overview_panorama as optics
from .build_panorama_visible_contacts import packed_rgb, supported
from .continuous_chunk import MAX_STEREO_SKEW_NS
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


SCHEMA = "registered-real-panorama-station-parallax-v1"
CAPTURE_SCHEMAS = {"original-orchard-separate-rendered-parallax-stations-v1",
                   "signed-original-orchard-displaced-park-optical-v1"}


def relation(label, corroborated, panorama):
    if corroborated and supported(panorama,label):
        return "target_supported"
    if any(x<=-5. or x>=261. for x in label):
        return "target_outside_panorama"
    return "appearance_unresolved"


def extract(a):
    act,opt = map(read,(a.manifest,a.optical_split))
    if act["overview_panorama"]!=optics.document():
        raise ValueError("Use the unchanged real policy panorama")
    held = ({r["tree"] for r in act["rows"] if r["split"]!="train"} |
            {r["tree"] for r in opt["rows"] if r["role"]!="train"})
    train = {(r["site"],r["tree"]) for r in act["rows"] if r["split"]=="train"}
    inputs = fingerprints([a.manifest,a.optical_split,*a.capture,Path(__file__),Path(optics.__file__)])
    rows, images, native, labels, seen = [],[],[],[],set()
    for path in a.capture:
        summary = read(path)
        if summary["schema"] not in CAPTURE_SCHEMAS:
            raise ValueError("Use only actual original orchard exposure reports")
        require_hashes(summary["inputs"])
        for outcome in summary["results"]:
            location = outcome.get("receipt") or outcome.get("capture")
            if outcome["exit"]!=0 or not location:
                continue
            receipt = Path(location)
            sample = read(receipt)
            tree,site,view = sample["tree"],sample["site"],sample["view"]
            if tree in held or (site,tree) not in train or set(view)!={"wrist",*optics.CAMERA_YAW}:
                raise ValueError("Do not attach unregistered frames or any held-tree label")
            t = [v["stamp_ns"] for v in view.values()]
            if max(t)-min(t)>MAX_STEREO_SKEW_NS or any(not v["bracket"][0]["stamp_ns"]<=v["stamp_ns"]<
                                                       v["bracket"][1]["stamp_ns"] for v in view.values()):
                raise ValueError("Do not mix exposures or measured camera locations from different times")
            uid = site,tuple(round(v,4) for v in sample["requested"])
            if uid in seen:
                raise ValueError("Duplicate configured base stations cannot count as new geometry")
            seen.add(uid)
            sample_pins = sample["inputs"]
            files = {key:receipt.parent/(key+".png") for key in view}
            if any(str(f) not in sample_pins for f in files.values()):
                raise ValueError("All four original unmarked RGBs must be signed")
            if any(inputs[k]!=sample_pins[k] for k in inputs.keys()&sample_pins.keys()):
                raise ValueError("Original optics, plant or a source frame was replaced between captures")
            inputs |= sample_pins|fingerprints([receipt])
            rays = {key:packed_rgb(src) for key,src in files.items()}
            panorama = optics.project({key:rays[key] for key in optics.CAMERA_YAW})
            mark = sample["supervision_pixel"]
            if not all(map(math.isfinite,mark)):
                raise ValueError("Invalid independent physical projection")
            role = relation(mark,sample["visual_corroborated"],panorama)
            rows.append(dict(site=site,tree=tree,receipt=str(receipt),status=role,
                visible_lenses={k:d["status"] for k,d in sample["rays"].items()},scope="train"))
            images.append(panorama)
            native.append(np.stack([rays[k] for k in ("wrist","center","left","right")]))
            labels.append(mark)
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        if r["status"]=="target_supported":
            groups[r["site"]].append(i)
    pairs = [(i,j) for group in groups.values() for i,j in combinations(group,2) if math.dist(labels[i],labels[j])>=8.]
    bins = {tuple(math.floor(x/16) for x in labels[i]) for group in groups.values() for i in group}
    if len(groups)<6 or len(bins)<12 or len(pairs)<4:
        raise ValueError(f"Real parallax still lacks coverage: {len(groups)} trees, {len(bins)} bins, {len(pairs)} same-fruit pairs")
    require_hashes(inputs)
    a.output.mkdir(parents=True,exist_ok=False)
    arrays = a.output/"optical_pairs.npz"
    np.savez_compressed(arrays,panorama=np.stack(images),camera_rgb=np.stack(native),label_only=np.asarray(labels,dtype=np.float32),
                        pair_indices=np.asarray(pairs,dtype=np.int64))
    counts = dict(status=dict(Counter(r["status"] for r in rows)),trees=len(groups),supported_bins=len(bins),pairs=len(pairs))
    save(a.output/"dataset.json",dict(schema=SCHEMA,counts=counts,rows=rows,arrays=str(arrays),
         inputs=inputs|fingerprints([arrays]),
         scope="Optical training only. An unresolved appearance is never a negative. Bracketed pose and projections are labels, not model observations."))
    print(json.dumps(counts),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda s:Path(s).resolve()
    for key in ("manifest","optical-split","output"):
        p.add_argument("--"+key,type=path,required=True)
    p.add_argument("--capture",type=path,required=True,action="append")
    extract(p.parse_args())
