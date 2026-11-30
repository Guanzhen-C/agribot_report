"""Measure future sensor evidence independently of the learned terminal stem mask."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .stem_axis import CROP, features, jaw_intercept, stem_in_shell, surface_labels
from .stem_transport import MIN_FRAGMENT_COUNT, corroborate
from .terminal_view_plan import SCHEMA


MIN_RAY_CHANGE_M = .0015


def labels(native, moved, item):
    if not (np.allclose(native["shell_in_world"],moved["shell_in_world"],atol=1.e-6,rtol=0.) and
            np.allclose(native["tcp_in_base"],moved["tcp_in_base"],atol=1.e-7,rtol=0.)):
        raise ValueError("Paired counterfactual changed the checked camera calibration")
    _,xyz,roi = features(native["wrist_rgb"],native["wrist_depth_m"])
    depth = native["wrist_depth_m"][CROP]
    without = moved["wrist_depth_m"][CROP]
    reveals = np.isfinite(depth)&(~np.isfinite(without)|(without>depth+MIN_RAY_CHANGE_M))
    socket = item["socket_pose"]
    fruit = [*socket[:3],*Rotation.from_euler("xyz",socket[3:]).as_quat()]
    axis = stem_in_shell(fruit,item["stem_m"],native["tcp_in_base"],native["base_in_world"])
    geom = surface_labels(xyz,roi,axis)
    paired = geom&reveals
    patch = roi&(xyz[...,0]>=-.026)&(xyz[...,0]<=-.008)
    raw = int((geom&patch).sum())
    measured = corroborate(axis,dict(prob=paired,xyz=xyz,roi=roi,cutoff=.5))
    return dict(geometry_only_points=raw, paired_points=int((paired&patch).sum()),
                verified=bool(measured["verified"]),inliers=measured["inliers"],
                nominal_jaw_offset_m=jaw_intercept(axis)), paired&patch


def run(capture, output):
    cfg = read(capture)
    require_hashes(cfg["inputs"])
    if cfg["schema"]!=SCHEMA:
        raise ValueError("Only use recorded poses from the declared arm library")
    catpath = Path(cfg["catalogue"])
    book = {s["site"]:s for s in read(catpath)["sites"]}
    input_files = fingerprints([capture,catpath,Path(__file__)])
    records = []
    for entry in cfg["records"]:
        rows = []
        for action in (entry["selected"] or {}).get("actions",[]):
            i = action["index"]
            sample = entry["frames"][str(i)]
            original,absent = [sample[s] for s in ("terminal","terminal_without_stem")]
            row=dict(index=i,angle=action["angle"])
            if "path" not in original or "path" not in absent:
                rows.append(row|dict(status="unmeasured"))
                continue
            signed = {r["path"]:r["sha256"] for r in (original,absent)}
            require_hashes(signed)
            with np.load(original["path"],allow_pickle=False) as native, np.load(absent["path"],allow_pickle=False) as no_stem:
                data,mask = labels(native,no_stem,book[entry["site"]])
            input_files.update(signed)
            # Store just the small set of verified image pixels for later inspection.
            v,u = np.nonzero(mask)
            rows.append(row|dict(status="measured",**data,source_signed=signed,
                 terminal_stem_uv=np.column_stack((CROP[1].start+u*CROP[1].step,CROP[0].start+v*CROP[0].step)).tolist()))
        records.append(dict(tree=entry["tree"],site=entry["site"],split=entry["split"],rows=rows))
        if rows:
            print(json.dumps(dict(tree=entry["tree"],split=entry["split"],
                   counts=[r.get("paired_points") for r in rows],positives=sum(bool(r.get("verified")) for r in rows))),flush=True)
    totals = Counter()
    for r in records:
        totals[r["split"]+"_trees"]+=1
        totals[r["split"]+"_actions"]+=len(r["rows"])
        if any(z.get("verified") for z in r["rows"]) and any(z.get("verified") is False for z in r["rows"]):
            totals[r["split"]+"_within_fruit_contrasts"]+=1
    save(output,dict(schema=SCHEMA,records=records,minimum_fragment_count=MIN_FRAGMENT_COUNT,inputs=input_files,
         totals=totals,scope="Stem-cylinder membership AND a fixed-ray response to removing only the rendered stem. "
         "Late frames and exact labels are evaluation/supervision only; neither proves physical grasp."))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("capture","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    args=p.parse_args()
    run(args.capture,args.output)


if __name__=="__main__":
    main()
