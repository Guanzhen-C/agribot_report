"""Export actual half-closed gripper observations before a verified opposed hold."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import orchard_overview_panorama as optics
from .build_native_joint_labels import valid_fk
from .build_orchard_panorama import joined, packed_rgb
from .continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_CMD_AGE_NS, MAX_GAP_M, PERIOD_NS, relative_actions
from .continuous_dataset import age_allowed, read_windows, sha256
from .continuous_joint_observation import index_frames, recorded_state
from .native_joint_chunk import NativeChunk
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save
from .project_verified_jaw_closure import MAX_ASYMMETRY_M


SCHEMA = "original-physical-native-close-continuation-v1"


def continuation(gap, raw):
    if raw.shape != (HORIZON, 8) or not np.isfinite(raw).all() or not .0045 <= gap < .72*MAX_GAP_M:
        return None
    width = raw[:, 6:].sum(axis=1)
    now = width[:EXECUTE_STEPS]
    if (np.max(np.abs(raw[:, 6] - raw[:, 7])) > MAX_ASYMMETRY_M or
            max(now) > gap + .0002 or np.any(np.diff(now) > .0002) or
            gap - now[-1] < .0014 or width[:2*EXECUTE_STEPS].min() > .0031):
        return None
    projected = raw.copy()
    projected[:, 6:] = .5*width[:, None]
    if not np.array_equal(projected[:, 6:].sum(axis=1), width):
        raise ValueError("Must preserve the exact total jaw target")
    return projected


def export(a):
    bank, order = read(a.manifest), read(a.order)
    blocked = {r["tree"] for r in bank["rows"] if r["split"] != "train"}
    allowed = {(r["tree"], r["site"]) for r in bank["rows"] if r["split"] == "train"}
    teachers = {x["site"]: x for x in order["rows"] if x["kind"] == "teacher"}
    plant = NativeChunk(a.urdf)
    pins = order["inputs"] | fingerprints([a.manifest, a.urdf, a.order, Path(__file__)])
    require_hashes(pins)
    images, states, actions, rows = [], [], [], []
    skipped = Counter()
    for source in sorted(a.collection.glob("trials/*/verified_perturbed_to_tray.json")):
        proof = read(source)
        site, tree = proof["site"], proof["tree"]
        root, signed = source.parent, proof["signed"]
        verified = teachers.get(site)
        if (tree in blocked or (tree, site) not in allowed or not verified or
                verified["outcomes_sim_s"]["break"] != [proof["break_sim_s"]] or
                order["inputs"].get(str(source)) != sha256(source) or
                sha256(root/"scene/vehicle.urdf") != pins[str(a.urdf)] or
                len(proof["tray_witnesses"]) < 5):
            raise ValueError("Keep only signed physical hold and tray recordings from original training trees")
        event = verified["first_contact"]["both_stem_in_bucket"]
        earlier_tick = event["after_ns"]
        close_start = verified["first_close"]["published_ns"]
        tape = Path(proof["episode"])
        views, side = map(index_frames, (tape/"samples.jsonl", tape/"side_lenses.jsonl"))
        windows, _ = read_windows(tape, HORIZON)
        require_hashes(signed)
        for w in windows:
            t = w.stamp_ns
            if not close_start < t <= earlier_tick:
                continue
            state = recorded_state(w)
            future = [views[t+j*PERIOD_NS] for j in range(1, HORIZON+1)]
            motor = np.asarray([r["command_joints"] for r in future])
            label = continuation(state[7], motor)
            if label is None:
                continue
            stereo = joined(views[t], side[t], t) if t in side else None
            if stereo is None:
                skipped["no synchronized side lenses"] += 1
                continue
            target = np.asarray([r["target"] for r in future])
            if (not valid_fk(plant.arm, state[8:], state[:8]) or
                    not np.allclose(relative_actions(state[:8], target), w.actions, rtol=0., atol=1.e-7) or
                    any(not age_allowed(r, "command_ns", MAX_CMD_AGE_NS) for r in future) or
                    any(abs(q[6:].sum()-r[7]) > 1.e-7 or not valid_fk(plant.arm, q[:6], r)
                        for q, r in zip(motor, target, strict=True))):
                raise ValueError("A continued closure must match the original action and feedback exactly")
            try:
                native = plant.encode(state[8:], label)
            except ValueError:
                skipped["incompatible native rate"] += 1
                continue
            wrist, center = w.tracks
            rgb = dict(center=center, left=tape/stereo["left"], right=tape/stereo["right"])
            if not {str(x) for x in (wrist, *rgb.values())} <= signed.keys():
                raise ValueError("A closure continuation exposure is not in the physical receipt")
            images.append(np.stack((packed_rgb(wrist), optics.project({k: packed_rgb(p) for k, p in rgb.items()}))))
            states.append(state)
            actions.append(native)
            rows.append(dict(tree=tree, site=site, proof=str(source), time_ns=t, feedback_gap_m=float(state[7]),
                             gap_after_four_m=float(label[EXECUTE_STEPS-1, 6:].sum())))
        pins |= signed
    counts = Counter(r["tree"] for r in rows)
    if len(counts) < 3 or len(rows) < 7:
        raise ValueError(f"Need several physical trees with measured partially closed examples, got {counts}; {skipped}")
    require_hashes(pins)
    a.output.mkdir(parents=True, exist_ok=False)
    data = a.output/"observed_continuation.npz"
    np.savez_compressed(data, images=np.stack(images), state=np.stack(states), actions=np.stack(actions))
    save(a.output/"dataset.json", dict(schema=SCHEMA, rows=rows, trees=dict(counts), skipped=dict(skipped),
        arrays=str(data), inputs=pins|fingerprints([data]),
        scope="Actual four cameras and measured half-closed state before real opposed stem hold. "
              "Targets preserve six motor commands and total gap. No held apple frames or runtime physical geometry."))
    print(json.dumps(dict(windows=len(rows), trees=dict(counts), skipped=dict(skipped))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "urdf", "collection", "order", "output"):
        parser.add_argument("--"+key, required=True, type=lambda p: Path(p).resolve())
    export(parser.parse_args())
