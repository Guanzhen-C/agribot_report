"""Seal the measured launch and the genuinely synchronized four-camera evidence."""

import argparse
import json
from pathlib import Path

from .. import orchard_overview_panorama as optics
from ..continuous_chunk import MAX_CAMERA_AGE_NS, MAX_STEREO_SKEW_NS
from ..continuous_joint_observation import index_frames
from .approach_capture import fingerprints, require_hashes
from .collect_wrist_view_reacquisition import packed, support
from .joint_stations import read, save
from .register_stowed_visual_direction_cohort import SCHEMA, negative_launch


def optical(proof, task, status):
    d = read(proof)
    if (status["exit"]!=0 or str(proof)!=status["verified"] or
            any(d[k]!=task[k] for k in ("site","tree","reference","park")) or len(d["tray_witnesses"])!=5):
        raise ValueError("Use the same signed newly recorded physical attempt")
    witness,pins = negative_launch(proof)
    root,tape = proof.parent,Path(d["episode"])
    config_file = root/"scene/rdk/mission.json"
    scene = read(config_file)
    optics.require_mount(scene["task_overview_pose"])
    angles = scene["research_overview_yaw_offsets_rad"]
    if (abs(scene["research_overview_hfov_rad"]-optics.WIDE_FOV)>1.e-8 or
            any(abs(angles[k if k!="center" else "wide"]-v)>1.e-8 for k,v in optics.CAMERA_YAW.items())):
        raise ValueError("Different camera extrinsics may not supervise the original VLA")
    raw = tape/"side_lenses.jsonl"
    center,side = map(index_frames,(tape/"samples.jsonl",raw))
    pins |= fingerprints([config_file,raw,Path(__file__)])
    admitted = []
    for w in witness["actual_prefixes"]:
        t = w["stamp_ns"]
        if t not in side:
            continue
        position,extra = center[t],side[t]
        stamps = extra["stamps_ns"]
        if (set(stamps)!={"wrist","wide","left","right"} or stamps["wrist"]!=position["wrist_ns"] or
                stamps["wide"]!=position["overview_ns"] or max(stamps.values())-min(stamps.values())>MAX_STEREO_SKEW_NS or
                any(type(n) is not int or not 0<=t-n<=MAX_CAMERA_AGE_NS for n in stamps.values()) or
                extra["frames"]!={k:f"{t}_{k}.jpg" for k in ("left","right")}):
            continue
        wrist,view = (tape/position[k] for k in ("wrist","overview"))
        if any(str(p) not in d["signed"] for p in (wrist,view)):
            raise ValueError("Original wrist and forward frames must already be signed")
        cameras = dict(center=view,left=tape/extra["frames"]["left"],right=tape/extra["frames"]["right"])
        panorama = optics.project({k:packed(p) for k,p in cameras.items()})
        if support(panorama,witness["same_fruit_projected_uv"]):
            admitted.append(w|dict(camera_stamps_ns=stamps,source_files=[str(wrist),*(str(p) for p in cameras.values())]))
            pins |= fingerprints(cameras.values())
    return dict(site=d["site"],tree=d["tree"],proof=str(proof),source=str(tape),
        projected_uv=witness["same_fruit_projected_uv"],actual_lateral_windows=len(witness["actual_prefixes"]),
        synchronized_supported_launch=admitted),pins


def run(a):
    protocol = a.campaign/"protocol.json"
    overall = read(protocol)
    if overall["stowed_visual_direction"]!=SCHEMA:
        raise ValueError("Use the preregistered original counterdirection training cohort")
    pins = overall["inputs"]|fingerprints([protocol,Path(__file__)])
    results = []
    for task in overall["tasks"]:
        name = task["key"]
        path = a.campaign/"results"/(name+".json")
        if not path.is_file() and a.partial:
            continue
        status = read(path)
        pins |= fingerprints([path])
        if status["verified"] is None:
            continue
        row,inputs = optical(a.campaign/"trials"/name/"verified_stow_to_tray.json",task,status)
        if any(pins[k]!=inputs[k] for k in pins.keys()&inputs.keys()):
            raise ValueError("Optical and physical trial provenance conflict")
        pins |= inputs
        results.append(row)
    require_hashes(pins)
    save(a.output,dict(results=results,inputs=pins,scope="Original RGB at specified times. "
        "Color corroborates a projection but is not a guaranteed fruit identity label. No actor inputs are changed."))
    print(json.dumps([(r["site"],r["actual_lateral_windows"],len(r["synchronized_supported_launch"])) for r in results]),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("campaign","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--partial",action="store_true")
    run(p.parse_args())
