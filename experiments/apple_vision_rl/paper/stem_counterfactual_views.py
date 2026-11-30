"""Measure visible metric stem support by paired native stem-only removal."""

import argparse
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from parked_scene import WRIST_FOV
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_stations import read, save


SCHEMA = "native-depth-stem-only-counterfactual-v1"
FOV, HEIGHT, WIDTH = WRIST_FOV, 240, 320
MIN_REMOVAL_M = .002
MIN_STRONG_SPAN_M = .024
MIN_STRONG_BINS = 5
STEM_RADIUS_WITH_NOISE_M = .00245


def remove_stems(path, names):
    tree = ET.parse(path)
    world = tree.find("world")
    background = world.find("model[@name='orchard_background_apples']/link")
    if len(set(names))!=len(names) or background is None:
        raise ValueError("Only registered distinct native background stems can be counterfactually removed")
    found = []
    for name in names:
        stem = background.find(f"visual[@name='{name}_stem']")
        if stem is None or background.find(f"visual[@name='{name}_apple']") is None:
            raise ValueError(f"Native fruit and its separate stem must both be present: {name}")
        background.remove(stem)
        found.append(stem.get("name"))
    tree.write(path,encoding="utf-8")
    return found


def stem_mask(grown, removed, camera, socket, branch):
    if (grown.shape!=removed.shape or grown.shape!=(HEIGHT,WIDTH) or
            not np.isfinite([*camera,*socket,*branch]).all()):
        raise ValueError("Native paired calibrated RGB-D is required for visibility labels")
    visible = np.isfinite(grown)&(grown>.025)&(~np.isfinite(removed)|(removed>grown+MIN_REMOVAL_M))
    row,col = np.nonzero(visible)
    focal = (WIDTH/2)/math.tan(FOV/2.)
    depth = grown[row,col]
    optical = np.column_stack((depth,(WIDTH/2-col)*depth/focal,(HEIGHT/2-row)*depth/focal))
    points = Rotation.from_quat(camera[3:]).apply(optical)+camera[:3]
    axis = np.subtract(branch,socket)
    length = np.linalg.norm(axis)
    if not .025<=length<=.09:
        raise ValueError("Not the original rendered orchard stem")
    axis /= length
    relative = points-socket
    station = relative@axis
    radial = np.linalg.norm(relative-station[:,None]*axis,axis=1)
    on_stem = (radial<=STEM_RADIUS_WITH_NOISE_M)&(.002<=station)&(station<=length-.002)
    extrema = station[on_stem]
    span = float(np.ptp(extrema)) if len(extrema) else 0.
    bins = int(np.unique(np.floor(extrema/.004)).size)
    mask = np.zeros(grown.shape,dtype=bool)
    mask[row[on_stem],col[on_stem]] = True
    return mask,dict(pixels=int(on_stem.sum()),axial_span_m=span,occupied_slabs=bins,
                     strong=span>=MIN_STRONG_SPAN_M and bins>=MIN_STRONG_BINS)


def capture(directory, output):
    if (os.environ.get("ROS_LOCALHOST_ONLY"),os.environ.get("ROS_DOMAIN_ID"))!=("1","95"):
        raise RuntimeError("Use the isolated research-only probe")
    import rclpy
    from simulate import gazebo
    from .survey import Probe, survey_scene
    cfg,summary = (read(directory/n) for n in ("protocol.json","summary.json"))
    require_hashes(cfg["inputs"])
    if summary["protocol_sha256"]!=file_hash(directory/"protocol.json"):
        raise ValueError("Native view archive changed")
    cat_path = Path(cfg["catalogue"])
    catalog = read(cat_path)
    require_hashes(catalog["fingerprints"])
    cases = {c["tree"]:c for c in cfg["cases"]}
    items = {s["site"]:s for s in catalog["sites"]}
    output.mkdir(parents=True,exist_ok=False)
    (output/"pairs").mkdir()
    world = output/"world.sdf"
    survey_scene(Path(catalog["source"]),world)
    removed = remove_stems(world,[cases[t]["site"] for t in cases])
    source = fingerprints([directory/"protocol.json",directory/"summary.json",cat_path,world,Path(__file__)])
    results = []
    rclpy.init()
    probe = Probe()
    try:
        with gazebo(output,output/"gazebo.log") as (proc,_), (output/"pairs.jsonl").open("x",buffering=1) as log:
            probe.wait_for_simulator()
            for row in summary["records"]:
                t,i = row["tree"],row["action"]
                if proc.poll() is not None:
                    raise RuntimeError("Camera process exited before the counterfactual census was complete")
                info = dict(tree=t,action=i)
                if "path" not in row:
                    info["error"] = "Original image unavailable"
                else:
                    native = Path(row["path"])
                    require_hashes({str(native):row["sha256"]})
                    site = items[cases[t]["site"]]
                    with np.load(native,allow_pickle=False) as f:
                        camera,d = f["camera_in_world"],f["depth_m"]
                    try:
                        alternate = probe.take(camera[:3].tolist(),camera[3:].tolist())
                    except (TimeoutError,RuntimeError) as err:
                        info["error"] = str(err)
                    else:
                        mask, metrics = stem_mask(d,alternate["depth_m"],camera,site["socket_pose"][:3],site["branch_anchor"])
                        dest = output/"pairs"/f"{t:03d}_{i:02d}.npz"
                        np.savez_compressed(dest,**alternate,stem_mask=mask)
                        info.update(native=str(native),native_sha256=row["sha256"],counterfactual=str(dest),
                                    sha256=file_hash(dest),site=site["site"],**metrics)
                log.write(json.dumps(info,allow_nan=False)+"\n")
                results.append(info)
                if i==5:
                    print(json.dumps(dict(tree=t,pairs=len(results),strong=sum(bool(r.get("strong")) for r in results))),flush=True)
    finally:
        probe.destroy_node()
        rclpy.try_shutdown()
    save(output/"summary.json",dict(schema=SCHEMA,inputs=source,removed_visuals=removed,records=results,
         minimum_span_m=MIN_STRONG_SPAN_M,min_slabs=MIN_STRONG_BINS,
         scope="Calibrated synthetic labels for learning/evaluation only. Removing visuals never occurs in a live grasp."))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--views",type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--output",type=lambda s:Path(s).resolve(),required=True)
    a = p.parse_args()
    capture(a.views,a.output)


if __name__=="__main__":
    main()
