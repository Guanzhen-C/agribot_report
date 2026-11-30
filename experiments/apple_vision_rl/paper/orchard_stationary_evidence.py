"""Audit a stationary approach without implying a mobile completion."""

import argparse
import json
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints,require_hashes
from .heldout_results import unique
from .joint_stations import read,save
from .orchard_native_direction_pair import WRIST_MODE
from .orchard_wrist_reacquisition import METHOD,MODES,may_aim


def run(root):
    from .live_mechanical_audit import audit_one
    from .live_mechanical_wrist import sensor_reprojected_click
    from .stem_match_plan import pose_gap

    protocol=root/"protocol.json"
    cfg=read(protocol)
    require_hashes(cfg["inputs"])
    if "stationary" not in cfg["scope"] or "no drive" not in cfg["scope"]:
        raise ValueError("The raw run must be an explicitly registered stationary experiment")
    signed=cfg["inputs"]|fingerprints([protocol,Path(__file__)])
    correction=root/"measured_spawn.json"
    if correction.is_file():
        require_hashes(read(correction)["inputs"])
        signed |= fingerprints([correction])
    rows=[]
    for variant in MODES:
        t=cfg["tree"]
        branch=root/variant/f"tree_{t:03d}"/METHOD
        original=audit_one(branch,t,WRIST_MODE,cfg["archive"],signed)
        place=Path(original["directory"])
        row=dict(variant=variant,**original)
        rows.append(row)
        if not (place/"harvest.json").is_file():
            row.update(verified_wrist=False,aim_used=False)
            continue
        trace=place/"harvest.json"
        h=read(trace)["events"]
        mission=read(place/"mission.json")
        if mission["navigation"] or mission["physical_can"]:
            raise ValueError("Unexpected vehicle motion in the stationary experiment")
        cue=unique(h,"native_checked_wrist_cue")
        aim=unique(h,"orchard_measured_aim_only")
        if aim:
            old=cfg["archive"]
            with np.load(place/"whole_task/visual_target_frame.npz",allow_pickle=False) as live:
                uv,point=sensor_reprojected_click(live["camera_in_base"],aim["actual_base"],old)
            if (variant!="aim_only" or not cue or uv!=aim["projected_pixel"] or
                    not may_aim(point,True,pose_gap(aim["actual_base"],old["base"])) or
                    (aim["prior_frame"],aim["prior_sha256"])!=(old["front_path"],old["front_sha256"]) or
                    not np.allclose(aim["local_point"],point,atol=1e-9,rtol=0) or
                    not np.allclose(cue["point"],point,atol=1e-9,rtol=0)):
                raise ValueError("A live wrist cue does not reproduce from the previous measured frame")
        row.update(aim_used=aim is not None,verified_wrist=original["acquired"],full_mobile_task=False)
    save(root/"verified_parked.json",dict(inputs=signed,rows=rows,
         scope="Physically verified stationary result only; no mobile or independent tree performance claim."))
    print(json.dumps([{k:r.get(k) for k in ("variant","aim_used","verified_wrist","actual_camera_parallax_m",
        "bilateral_pad_matches","full_parked_task","error")} for r in rows]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=lambda x:Path(x).resolve(),required=True)
    a=p.parse_args()
    run(a.root)
