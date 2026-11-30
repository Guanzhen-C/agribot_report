"""Export measured, open-jaw approach prefixes from certified original training picks."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import orchard_overview_panorama as optics
from .build_native_joint_labels import valid_fk
from .build_native_pinch_axis_curriculum import contact_pose
from .build_orchard_panorama import joined, packed_rgb
from .build_panorama_visible_contacts import raster, supported
from .build_verified_wrist_panorama_grounding import wrist_pixel
from .continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_CMD_AGE_NS, MAX_GAP_M, MAX_JOINT_AGE_NS, PERIOD_NS
from .continuous_dataset import age_allowed, read_windows, sha256
from .continuous_joint_observation import index_frames, recorded_state
from .native_joint_chunk import NativeChunk
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


SCHEMA = "original-native-measured-stem-progress-14-plus-native7-v1"
RANGES = ("outer", "inner")


def advance(initial, endpoint, stem):
    if min(initial[7], endpoint[7]) < .82*MAX_GAP_M:
        return None
    before = float(np.linalg.norm(initial[:3]-stem))
    after = float(np.linalg.norm(endpoint[:3]-stem))
    if .025 <= before <= .35 and before-after >= .002:
        return ("outer" if before > .095 else "inner"), before, after
    return None


def run(a):
    manifest = read(a.manifest)
    if manifest["overview_panorama"] != optics.document():
        raise ValueError("Require the same panorama projection consumed by the native VLA")
    train = {(r["tree"], r["site"]) for r in manifest["rows"] if r["split"] == "train"}
    held = {r["tree"] for r in manifest["rows"] if r["split"] != "train"}
    arm = NativeChunk(a.urdf)
    campaign = a.collection/"protocol.json"
    registry = read(campaign)
    if registry.get("joint_axis") != 5:
        raise ValueError("Use the enrolled physical fifth-axis campaign, not synthetic trajectories")
    pins = registry["inputs"] | fingerprints([a.manifest, a.urdf, campaign, Path(__file__)])
    rows, images, states, controls, endpoints = [], [], [], [], []
    rejected = Counter()
    for proof in sorted(a.collection.glob("trials/*/verified_perturbed_to_tray.json")):
        d = read(proof)
        trial = proof.parent
        if (d["schema"] != "original-physical-open-pinch-pose-correction-v1" or not d.get("original_fifth_axis_reserve") or
                d["complete_route"] or (d["tree"], d["site"]) not in train or d["tree"] in held or
                len(d["tray_witnesses"]) != 5 or sha256(trial/"scene/vehicle.urdf") != pins[str(a.urdf)]):
            raise ValueError("Only same-plant, training-only, complete original physical picks may be exported")
        tape = Path(d["episode"])
        sample_file, side_file = tape/"samples.jsonl", tape/"side_lenses.jsonl"
        physical, corrected = trial/"physical_pick.json", trial/"joint_pose_correction.json"
        signed = d["signed"]
        if any(str(p) not in signed for p in (sample_file, side_file, physical, corrected)):
            raise ValueError("The actual motion and contact windows must be signed before export")
        if any(pins[k] != signed[k] for k in pins.keys() & signed.keys()):
            raise ValueError("Conflicting source receipts")
        pins |= signed | fingerprints([proof])
        pick = read(physical)
        grip = round(pick["grip"]["sim_s"]*1.e9)
        correction = read(corrected)["stamp_ns"]
        if (pick["site"] != d["site"] or pick["grip"]["fruit"] != pick["break_event"]["fruit"] or
                not (pick["break_event"]["left"] and pick["break_event"]["right"]) or
                not correction < grip < round(pick["break_event"]["sim_s"]*1.e9)):
            raise ValueError("Require same-fruit opposed contact after the measured initial correction")
        samples, side = map(index_frames, (sample_file, side_file))
        stem = np.asarray(contact_pose(grip,samples)[:3])
        pano_pixel = raster(stem - np.asarray(optics.MOUNT[:3]))
        for window in read_windows(tape,HORIZON)[0]:
            t = window.stamp_ns
            u = t+EXECUTE_STEPS*PERIOD_NS
            if not correction <= t < u < grip or t not in side:
                continue
            start, end = samples[t], samples[u]
            state = recorded_state(window)
            finish = np.asarray(end["measured"])
            progress = advance(state, finish, stem)
            lenses = joined(start,side[t],t)
            if progress is None or lenses is None or not age_allowed(end,"feedback_ns",MAX_JOINT_AGE_NS):
                continue
            frames = [samples[t+k*PERIOD_NS] for k in range(1,HORIZON+1)]
            motor = np.asarray([f["command_joints"] for f in frames])
            targets = np.asarray([f["target"] for f in frames])
            if (not valid_fk(arm.arm,state[8:],state[:8]) or not valid_fk(arm.arm,end["measured_joints"][:6],finish) or
                    any(not age_allowed(f,"command_ns",MAX_CMD_AGE_NS) for f in frames) or
                    any(not valid_fk(arm.arm,q[:6],p) or abs(q[6:].sum()-p[7])>1.e-7 for q,p in zip(motor,targets,strict=True))):
                raise ValueError("The measured RGB start and endpoint must accompany the actual actuator timeline")
            gap = motor[:,6:].sum(axis=1)
            if (gap[:EXECUTE_STEPS].min() < .82*MAX_GAP_M or np.max(abs(motor[:,6]-motor[:,7])) > .0005 or
                    np.max(abs(motor[EXECUTE_STEPS-1,:6]-np.asarray(end["measured_joints"][:6]))) > .05):
                rejected["motor_feedback"] += 1
                continue
            symmetric = motor.copy()
            symmetric[:,6:] = .5*gap[:,None]
            try:
                action = arm.encode(state[8:],symmetric)
            except ValueError:
                rejected["native_contract"] += 1
                continue
            wrist, front = window.tracks
            cameras = dict(center=front,left=tape/lenses["left"],right=tape/lenses["right"])
            if any(str(p) not in signed for p in (wrist,*cameras.values())):
                raise ValueError("Unsigned optical exposure")
            wrgb, pano = packed_rgb(wrist), optics.project({k:packed_rgb(p) for k,p in cameras.items()})
            wp = wrist_pixel(state[:8],stem)
            visible = [supported(pano,pano_pixel), wp is not None and supported(wrgb,wp)]
            if not any(visible):
                rejected["no_optical_support"] += 1
                continue
            band, before, after = progress
            rows.append(dict(tree=d["tree"],site=d["site"],proof=str(proof),time_ns=t,end_ns=u,
                band=band,distance_before_m=before,distance_after_m=after,panorama_support=bool(visible[0]),
                wrist_support=bool(visible[1])))
            images.append(np.stack((wrgb,pano)))
            states.append(state)
            controls.append(action)
            endpoints.append(finish[:3])
    counts = {k:Counter(r["tree"] for r in rows if r["band"] == k) for k in RANGES}
    if (len(counts["inner"]) < 3 or len(counts["outer"]) < 3 or
            any(sum(c.values()) < 8 for c in counts.values())):
        raise ValueError(f"Insufficient real progress across distance bands and original training trees: {counts}; {rejected}")
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    data = a.output/"native_stem_progress.npz"
    np.savez_compressed(data,images=np.stack(images),state=np.stack(states),actions=np.stack(controls),
                        measured_endpoint_m=np.stack(endpoints))
    save(a.output/"dataset.json",dict(schema=SCHEMA,rows=rows,arrays=str(data),counts=counts,rejected=rejected,
        inputs=pins|fingerprints([data]),scope="Real measured motion after arm reserve correction from complete original training picks. "
        "Physical contact and range tags are export-only. Camera support is not ground-truth visibility. No new inference fields."))
    print(json.dumps(dict(windows=len(rows),counts=counts,rejected=rejected)),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("collection","manifest","urdf","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    run(p.parse_args())
