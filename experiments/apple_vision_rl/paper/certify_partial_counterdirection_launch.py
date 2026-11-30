"""Certify stowed launch footage separately from a later tray failure."""

import argparse
import json
from pathlib import Path

import numpy as np

from .. import orchard_overview_panorama as optics
from ..continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_CAMERA_AGE_NS, MAX_JOINT_AGE_NS, MAX_STEREO_SKEW_NS, PERIOD_NS
from ..continuous_dataset import age_allowed, read_windows, sha256
from ..continuous_joint_observation import index_frames
from ..parked_scene import STOW
from . import full_orchard_retimed_header_capture as headers
from .approach_capture import fingerprints, require_hashes
from .collect_wrist_view_reacquisition import contact_point, packed, panorama_pixel, support
from .joint_stations import read, save
from .register_stowed_visual_direction_cohort import SCHEMA as CAMPAIGN


SCHEMA = "stowed-camera-verified-precontact-launch-only-v1"


class InsufficientLaunch(ValueError):
    pass


def trial(a,cfg,case):
    root = a.campaign/"trials"/case["key"]
    result = a.campaign/"results"/(case["key"]+".json")
    failure = read(result)
    if failure["exit"]!=1 or failure["verified"] or failure["case"]!=case:
        raise ValueError("Only the exact failed original simulation can provide this limited receipt")
    log = result.with_suffix(".log")
    detail = log.read_text()
    if not any(error in detail for error in ("The actual loaded start changed during native planning",
                                               "The actual grip was lost before intentional release")):
        raise ValueError("An unverified earlier failure cannot donate task evidence")
    site,tree = case["site"],case["tree"]
    roster = read(a.manifest)["rows"]
    if not any((r["site"],r["tree"],r["split"])==(site,tree,"train") for r in roster) or any(
             r["tree"]==tree and r["split"]!="train" for r in roster):
        raise ValueError("No held fruit or tree may appear in the auxiliary training data")
    urdf = root/"scene/vehicle.urdf"
    if sha256(urdf)!=sha256(a.urdf):
        raise ValueError("The physically observed arm mount does not match the original")
    trace,harvest = root/"stem_trace.jsonl",root/"harvest.json"
    physics = [json.loads(l) for l in trace.read_text().splitlines()]
    grip, = (r for r in physics if r["event"]=="established_grip")
    detached, = (r for r in physics if r["event"]=="break")
    events = read(harvest)
    raw_touch, = (r for r in events["events"] if r["event"]=="stem_contacts_confirmed")
    park, = (r for r in events["events"] if r["event"]=="fixed_parking_pose_witness")
    if (events["physical_can"] is not False or events["harvested"] or
            any(r["event"]=="fruit_deposited_in_physics" for r in events["events"]) or
            grip["stem_broken"] or not all(detached[k] for k in ("left","right")) or
            not grip["fruit"]==detached["fruit"]==raw_touch["model"] or
            not park["sim_time"]<raw_touch["sim_time"]<=grip["sim_s"]<detached["sim_s"] or
            park["translation_m"]>.002 or park["rotation_rad"]>.003):
        raise ValueError("Real bilateral detachment and fixed parking must precede the failed tray stage")
    headers.verify_source_holds(root,[site])
    tape = root/"continuous"/site
    recording = tape/"recording.json"
    meta = read(recording)
    if meta["source"]!=str(root) or meta["site"]!=site or meta["terminal_hold_observed"] is not False:
        raise ValueError("Partial recording must not claim terminal custody")
    mission = root/"scene/rdk/mission.json"
    camera = read(mission)
    optics.require_mount(camera["task_overview_pose"])
    angles = camera["research_overview_yaw_offsets_rad"]
    if (abs(camera["research_overview_hfov_rad"]-optics.WIDE_FOV)>1.e-8 or
            any(abs(angles[k if k!="center" else "wide"]-v)>1.e-8 for k,v in optics.CAMERA_YAW.items())):
        raise ValueError("Require the original four camera calibration")
    streams = [tape/"samples.jsonl",tape/"side_lenses.jsonl"]
    samples,side = map(index_frames,streams)
    point = contact_point(round(grip["sim_s"]*1.e9),samples)
    u,v = panorama_pixel(point)
    if not (175.<=u<=245. and 50.<=v<=200.):
        raise ValueError("The proven original fruit is not in the missing panorama direction")
    stop = round(raw_touch["sim_time"]*1.e9)
    refs = []
    photos = []
    for w in read_windows(tape,HORIZON)[0]:
        t,after = w.stamp_ns,w.stamp_ns+EXECUTE_STEPS*PERIOD_NS
        if not round(park["sim_time"]*1.e9)<=t<t+HORIZON*PERIOD_NS<stop or t not in side:
            continue
        now,end = samples[t],samples[after]
        if (min(now["measured"][7],end["measured"][7])<.015 or
                max(abs(np.asarray(now["measured_joints"][:6])-STOW[:6]))>=.15 or
                not all(age_allowed(r,"feedback_ns",MAX_JOINT_AGE_NS) for r in (now,end))):
            continue
        dy = end["measured"][1]-now["measured"][1]
        if dy>=-.002:
            continue
        extra = side[t]
        ns = extra["stamps_ns"]
        if (set(ns)!={"wrist","wide","left","right"} or ns["wrist"]!=now["wrist_ns"] or ns["wide"]!=now["overview_ns"] or
                max(ns.values())-min(ns.values())>MAX_STEREO_SKEW_NS or any(not 0<=t-z<=MAX_CAMERA_AGE_NS for z in ns.values()) or
                extra["frames"]!={k:f"{t}_{k}.jpg" for k in ("left","right")}):
            continue
        wrist,center = w.tracks
        lenses = dict(center=center,left=tape/extra["frames"]["left"],right=tape/extra["frames"]["right"])
        if not support(optics.project({k:packed(p) for k,p in lenses.items()}),(u,v)):
            continue
        photos.extend([wrist,*lenses.values()])
        refs.append(dict(stamp_ns=t,after_ns=after,measured_lateral_m=float(dy),camera_stamps_ns=ns))
    if len(refs)<2:
        raise InsufficientLaunch("Insufficient real joint and camera evidence before physical contact")
    pins = cfg["inputs"]|fingerprints([a.manifest,a.urdf,Path(__file__),result,log,trace,harvest,urdf,mission,
             recording,root/headers.RAW_NAME,root/"retimed_dwell.jsonl",root/"arm_commands.jsonl",*streams,*photos])
    return dict(site=site,tree=tree,source=str(tape),initial_physical_grip_s=grip["sim_s"],
        actual_detachment_s=detached["sim_s"],first_contact_ns=stop,projected_uv=[u,v],
        synchronized_supported_launch=refs,complete_custody=False,role="stowed_launch_only"),pins


def run(a):
    path = a.campaign/"protocol.json"
    cfg = read(path)
    if cfg.get("stowed_visual_direction")!=CAMPAIGN:
        raise ValueError("Require the actual preregistered original training run")
    inputs = cfg["inputs"]|fingerprints([path,Path(__file__)])
    results,rejected = [],[]
    for case in cfg["tasks"]:
        if read(a.campaign/"results"/(case["key"]+".json"))["verified"]:
            continue
        try:
            row,pins = trial(a,cfg,case)
        except InsufficientLaunch as exc:
            rejected.append(dict(site=case["site"],reason=str(exc)))
            continue
        if any(pins[k]!=inputs[k] for k in pins.keys()&inputs.keys()):
            raise ValueError("Disagreeing original stage witnesses")
        results.append(row)
        inputs |= pins
    if not results:
        raise ValueError("No verified partial launch is available")
    require_hashes(inputs)
    save(a.output,dict(schema=SCHEMA,results=results,rejected=rejected,inputs=inputs,scope="Only the original synchronized pre-contact launch. "
        "Real detachment is independently checked. No carrying, deposit, terminal hold, or autonomous success labels."))
    print(json.dumps([(r["site"],len(r["synchronized_supported_launch"])) for r in results]),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("campaign","manifest","urdf","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    run(p.parse_args())
