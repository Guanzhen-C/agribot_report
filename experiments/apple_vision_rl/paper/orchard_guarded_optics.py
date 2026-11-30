"""Distinguish downstream projected stem blockage from inference failure using raw frames."""

import argparse
from collections import Counter
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_branch_view_design import stem_rays
from .orchard_branch_view_evidence import depth_evidence
from .orchard_canonical_observability import clean_stem_pixels, read_camera
from .orchard_oblique_mobile import METHOD, out_path
from .stem_axis_benchmark import load_models, maps
from .stem_transport_data import FULL_M, input_only, rgbd
from .stem_transport_fit import sensed


SUFFIX = ("", "_guarded_view_0", "_guarded_view_1", "_guarded_canonical", "_forecast_canonical_mid",
          "_deadline_canonical_0", "_deadline_canonical_1")


def scene_stem(world,mark,mission):
    obj, = ET.parse(world).findall(f"world/model[@name='{mark['model']}']")
    start = np.asarray(list(map(float,obj.findtext("pose").split())))
    if (start.shape!=(6,) or np.linalg.norm(start[:3]-np.asarray(mark["socket"]))>.001 or
            obj.findtext("static")!="false"):
        raise ValueError("Fixed evaluation ray registration does not match the sensed original fruit")
    length = mission["manifest"]["training_fruit_stem_m"][mark["model"]]
    return stem_rays(start[:3],Rotation.from_euler("xyz",start[3:]),length)


def audit(root,out):
    import torch

    torch.set_num_threads(2)
    proto = root/"protocol.json"
    cfg = read(proto)
    main = cfg["inputs"]|fingerprints([proto,Path(__file__)])
    require_hashes(main)
    models,rows = {},[]
    for j in cfg["jobs"]:
        folder = out_path(j)
        hp = folder/"harvest.json"
        if not hp.is_file():
            continue
        h = read(hp)["events"]
        mark = unique(h,"guarded_handoff_fixture")
        change = unique(h,"phase_challenge_position")
        if not mark or not change:
            continue
        sub = root/j["id"]/"fresh_front"/f"tree_{j['tree']:03d}"/METHOD
        tpath,world,mission = sub/"trial.json",folder/"scene/world.sdf",folder/"mission.json"
        trial, = read(tpath)["trials"]
        guard = Path(trial["guard"])
        center = Path(read(guard)["centering"])
        fit = Path(read(center)["fit"])
        main |= fingerprints([hp,tpath,world,mission,guard,center,fit])
        if fit not in models:
            f = read(fit)
            head = f["heads"][f["selected"]]
            network = load_models(head,"cpu")
            models[fit] = network,head["cutoff"]
            main |= f["plan"]
        network, cutoff = models[fit]
        points = scene_stem(world,mark,read(mission))
        source = np.asarray(change["initial"])
        q = np.asarray(change["axis"])
        records = []
        for phase in SUFFIX:
            fp = folder/"whole_task/raw"/f"step_{change['step']:02d}{phase}.npz"
            if not fp.is_file():
                continue
            # Camera lifetime and identity are audit concerns; geometry is not input to the head.
            pair = unique(h,"native_optical_joint_sync",frame=str(fp),accepted=True)
            if pair is None:
                continue
            require_hashes({str(fp):pair["sha256"]})
            main[str(fp)] = pair["sha256"]
            frame = rgbd(fp)
            dist = float(FULL_M-(np.asarray(frame["tcp"][:3])-source[:3])@q)
            plane = input_only(frame,dist)
            pred, = maps(network,"depth_mask",[plane],"cpu")
            prediction = sensed(plane|dict(prob=pred),cutoff)
            optical = depth_evidence(fp,points,mark["planned"])
            hits = len(clean_stem_pixels(read_camera(fp),points)[0])
            records.append(dict(phase=phase or "initial",raw=str(fp),stamp=frame["stamp"],predicted_axis=prediction,
                                physically_observed_stem_rays=hits,distance_m=dist,**optical))
        rows.append(dict(job=j["id"],optical_stages=records,
                         failure=(unique(h,"failed") or {}).get("error")))
    summary = {r["job"]:{v["phase"]:[v["physically_observed_stem_rays"],v["observed_fixture"],v["crop_rays"],
                                    v["predicted_axis"] is not None] for v in r["optical_stages"]} for r in rows}
    require_hashes(main)
    save(out,dict(inputs=main,cases=rows,summary=summary,
                  evaluations=Counter(v["phase"] for r in rows for v in r["optical_stages"]),
                  scope="Rendered stem geometry and physical fixture are audit-only. No synthesized images or changes to the frozen model."))
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root","output"):
        p.add_argument("--"+k,required=True,type=lambda s:Path(s).resolve())
    a = p.parse_args()
    audit(a.root,a.output)
