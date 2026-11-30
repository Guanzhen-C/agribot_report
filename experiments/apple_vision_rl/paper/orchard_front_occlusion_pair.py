"""Identify mounted-camera self-occlusion with a passive paired render."""

import argparse
import json
import os
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_stations import read, save


def foreground_depth(raw, clear, pixel):
    x,y=map(int,pixel)
    if not (2<=x<raw.shape[1]-2 and 2<=y<raw.shape[0]-2):
        raise ValueError("Depth association is outside the calibrated crop")
    c=clear[y-2:y+3,x-2:x+3]
    r=raw[y-2:y+3,x-2:x+3]
    good=np.isfinite(c)&np.isfinite(r)&(c>.04)&(r>.04)
    delta=c[good]-r[good]
    return dict(paired_pixels=len(delta),body_nearer_pixels=int((delta>.020).sum()),
                median_body_nearer_m=float(np.median(delta)) if len(delta) else None)


def run(root,output):
    from rclpy import init, try_shutdown
    from simulate import gazebo

    from .body_capture import observe,render_scene
    from .broad_wrist_cohort import visible_prompt
    from .collect import simulation_slot
    from .mobile_harvest_search import canopy_point
    from .survey import Probe

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("95","1"):
        raise RuntimeError("Run the paired render in its passive private Gazebo domain")
    paths=[root/s for s in ("nominations.json","front/observed.json","arm/checked.json")]
    cfg,base,arm=map(read,paths)
    require_hashes(cfg["inputs"]|base["inputs"]|arm["inputs"])
    cat=read(Path(cfg["catalogue"]))
    require_hashes(cat["fingerprints"])
    items={s["site"]:s for s in cat["sites"]}
    jobs=[tag for tag,a in arm["rows"].items() if a["robust_pair"] and any(
          p["status"]!="captured" for p in base["rows"][tag]["profiles"])]
    if not jobs:
        raise ValueError("No measured arm-pair station with an optical inconsistency")
    inputs=fingerprints([Path(__file__),*paths])
    rows=[]
    with simulation_slot():
        output.mkdir(exist_ok=False)
        world=output/"world.sdf"
        render_scene(Path(cat["source"]),world,False)
        inputs |= fingerprints([world])
        init()
        probe=Probe()
        try:
            with gazebo(output,output/"gazebo.log") as (_,_display):
                probe.wait_for_simulator()
                for tag in jobs:
                    saved=base["rows"][tag]
                    item=items[saved["site"]]
                    for entry in saved["profiles"]:
                        if not entry.get("front_path"):
                            continue
                        p0=Path(entry["front_path"])
                        count=entry["profile"]
                        raw,_=observe(probe,dict(base=entry["base"]),item)
                        clear=output/f"{tag}_{count:02d}.npz"
                        np.savez_compressed(clear,**raw)
                        inputs |= fingerprints([p0,clear])
                        cue=visible_prompt(raw["rgb"],raw["depth_m"],raw["camera_in_base"],raw["fov"],
                                           canopy_point(item,raw["measured_base"]))
                        evidence=None
                        with np.load(p0,allow_pickle=False) as former:
                            if (file_hash(p0)!=entry["front_sha256"] or
                                    not np.allclose(former["measured_base"],raw["measured_base"],rtol=0,atol=1e-6) or
                                    not np.allclose(former["camera_in_base"],raw["camera_in_base"],rtol=0,atol=1e-8)):
                                raise ValueError("The passive render changed the measured viewpoint")
                            if cue is not None:
                                evidence=foreground_depth(former["depth_m"],raw["depth_m"],np.asarray(cue[0])//2)
                        rows.append(dict(park=tag,tree=saved["tree"],site=saved["site"],profile=count,
                            with_body=entry["status"],without_body="captured" if cue is not None else "unpromptable",
                            pixel_no_body=cue[0] if cue is not None else None,
                            nearer=evidence,with_body_raw=str(p0),without_body_raw=str(clear)))
        finally:
            probe.destroy_node()
            try_shutdown()
    save(output/"pair.json",dict(inputs=inputs,rows=rows,scope="Passive diagnostic only: same tree, body pose and camera, "
          "only the stowed vehicle visuals omitted in the second frame. No invisible body used at runtime."))
    print(json.dumps([dict(park=r["park"],profile=r["profile"],with_body=r["with_body"],without_body=r["without_body"],
                     nearer=r["nearer"]) for r in rows]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","output"):
        p.add_argument("--"+key,type=lambda v:Path(v).resolve(),required=True)
    a=p.parse_args()
    run(a.root,a.output)
