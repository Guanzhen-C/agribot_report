"""Package physically recorded wrist escape actions without copying the main learner corpus."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import orchard_overview_panorama as optics
from .build_native_joint_labels import valid_fk
from .build_orchard_correction_corpus import clips
from .build_orchard_panorama import joined,packed_rgb
from .continuous_chunk import EXECUTE_STEPS,HORIZON,MAX_CMD_AGE_NS,MAX_GAP_M,PERIOD_NS,relative_actions
from .continuous_dataset import age_allowed
from .continuous_joint_observation import index_frames,recorded_state
from .native_joint_chunk import NativeChunk
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save


SCHEMA = "original-four-camera-wrist-inward-demonstration-v1"
NEAR_RAD = .240
MIN_FOUR_STEP_GAIN_RAD = .008


def inward_window(start,path,lower,upper):
    room = min(start-lower,upper-start)
    side = 1. if start-lower<upper-start else -1.
    gain = side*(np.asarray(path)[:EXECUTE_STEPS]-start)
    return .001<room<NEAR_RAD and gain.min()>=-.0005 and gain[-1]>=MIN_FOUR_STEP_GAIN_RAD


def build(a):
    terminal = a.capture/"verified_limit_corrections.json"
    optics_file = a.capture/"verified_four_lens_recovery.json"
    recorded = a.capture/"recorded_recoveries.json"
    verified,panoramas,source,manifest = map(read,(terminal,optics_file,recorded,a.manifest))
    if (verified["joint"]!=6 or len(verified["examples"])<2 or
            panoramas["cases"]!=[r for r in source["cases"] if r["status"]=="captured"] or
            manifest["overview_panorama"]!=optics.document()):
        raise ValueError("A wrist recovery needs the original witnessed captures and calibration")
    registry = dict(held_trees=sorted({r["tree"] for r in manifest["rows"] if r["split"]=="test"}),
                    route_validation_trees=sorted({r["tree"] for r in manifest["rows"] if r["split"]=="validation"}))
    allowed = {r["tree"] for r in manifest["rows"] if r["split"]=="train"}
    held = set(registry["held_trees"]+registry["route_validation_trees"])
    inventory = {r["site"]:r["tree"] for r in read(a.inventory)["rows"]}
    mission = a.capture/"scene/rdk/mission.json"
    scene = read(mission)
    optics.require_mount(scene["task_overview_pose"])
    angles = scene["research_overview_yaw_offsets_rad"]
    if (abs(scene["research_overview_hfov_rad"]-optics.WIDE_FOV)>1.e-8 or
            any(abs(angles[k if k!="center" else "wide"]-v)>1.e-8 for k,v in optics.CAMERA_YAW.items())):
        raise ValueError("The recorded four camera setup changed")
    pins = verified["inputs"]|panoramas["inputs"]|fingerprints([terminal,optics_file,recorded,mission,a.manifest,
        a.urdf,a.inventory,Path(__file__)])
    require_hashes(pins)
    examples = {r["recording"]:r for r in verified["examples"]}
    archive,_,signed = clips(recorded,inventory,registry)
    arm = NativeChunk(a.urdf)
    if Path(a.capture/"scene/vehicle.urdf").read_bytes()!=a.urdf.read_bytes():
        raise ValueError("The measured wrist capture must use the same mounted arm geometry")
    rows,images,states,commands = [],[],[],[]
    for site,tree,_proof,windows,_scope in archive:
        if tree not in allowed-held or tree!=inventory[site]:
            raise ValueError("Only known training trees can provide near-limit supervision")
        tape = windows[0][0].tracks[0].parent
        case = examples[tape.name]
        if case["end_rad"]-case["start_rad"]<.05 or not 0.<case["start_rad"]<=.22:
            raise ValueError("An acquired action did not physically move away from its limit")
        samples_path,sides_path = [tape/n for n in ("samples.jsonl","side_lenses.jsonl")]
        samples,sides = index_frames(samples_path),index_frames(sides_path)
        for w,stage in windows:
            t = w.stamp_ns
            if w.measured[7]<.72*MAX_GAP_M or t not in sides:
                continue
            pair = joined(samples[t],sides[t],t)
            if pair is None:
                continue
            state = recorded_state(w)
            if not .001<min(state[13]-arm.arm.lower[5],arm.arm.upper[5]-state[13])<NEAR_RAD:
                continue
            future = [samples[t+j*PERIOD_NS] for j in range(1,HORIZON+1)]
            q,p = (np.asarray([row[k] for row in future]) for k in ("command_joints","target"))
            if not inward_window(state[13],q[:,5],arm.arm.lower[5],arm.arm.upper[5]):
                continue
            if (not valid_fk(arm.arm,state[8:],state[:8]) or
                    any(not age_allowed(r,"command_ns",MAX_CMD_AGE_NS) for r in future) or
                    not np.allclose(relative_actions(state[:8],p),w.actions,atol=1.e-7,rtol=0.) or
                    any(abs(u[6:].sum()-v[7])>1.e-7 or not valid_fk(arm.arm,u[:6],v) for u,v in zip(q,p,strict=True))):
                raise ValueError("The original servo commands, the measured arm and image timestamp must agree")
            try:
                actions = arm.encode(state[8:],q)
            except ValueError:
                continue
            wrist,wide = w.tracks
            if any(str(p.resolve()) not in pins for p in w.tracks):
                raise ValueError("No unregistered optical observation may supervise the experiment")
            left,right = [tape/pair[k] for k in ("left","right")]
            panorama = optics.project({k:packed_rgb(p) for k,p in (("center",wide),("left",left),("right",right))})
            images.append(np.stack((packed_rgb(wrist),panorama)))
            states.append(state)
            commands.append(actions)
            rows.append(dict(tree=tree,site=site,episode=tape.name,stage=stage,time_ns=t))
            pins |= fingerprints([left,right])
        pins |= fingerprints([samples_path,sides_path])
    counts = Counter(r["episode"] for r in rows)
    if len(counts)<2 or len(rows)<8:
        raise ValueError(f"Insufficient native, causal, properly synchronized wrist recovery windows: {counts}")
    require_hashes(pins|signed)
    a.output.mkdir(parents=True,exist_ok=False)
    arrays = a.output/"native_wrist_demos.npz"
    np.savez_compressed(arrays,images=np.asarray(images),state=np.asarray(states),actions=np.asarray(commands))
    save(a.output/"dataset.json",dict(schema=SCHEMA,arrays=str(arrays),rows=rows,windows=dict(counts),
         inputs=pins|signed|fingerprints([arrays]),scope="Pre-contact wrist inward motion only; not placed fruit."))
    print(json.dumps(dict(windows=len(rows),by_episode=counts)),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("capture","manifest","inventory","urdf","output"):
        parser.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    build(parser.parse_args())
