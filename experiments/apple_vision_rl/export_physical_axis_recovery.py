"""Encode real four-camera recovery prefixes with their original six-axis targets."""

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


SCHEMA = "original-physical-axis-recovery-14-plus-native7-v1"
RECEIPTS = {4: ("original_joint_reserve", "original-physical-staged-fourth-axis-recovery-v1"),
            6: ("original_wrist_reserve", "original-physical-staged-sixth-axis-recovery-v1")}


def margin(pose, arm, j):
    q = np.asarray(pose)[..., j]
    return np.minimum(q-arm.lower[j], arm.upper[j]-q)


def witnessed_prefix(state, commands, arm, j):
    starting = margin(state[8:], arm, j)
    ending = margin(commands[:EXECUTE_STEPS], arm, j)
    return (.020 <= starting < .16 and ending.min() >= starting-.0005 and
            ending[-1] >= starting+.008 and state[7] >= .82*MAX_GAP_M and
            commands[:EXECUTE_STEPS, 6:].sum(axis=1).min() >= state[7]-.0006)


def export(a):
    manifest = read(a.manifest)
    allowed = {(r["tree"], r["site"]) for r in manifest["rows"] if r["split"] == "train"}
    held = {r["tree"] for r in manifest["rows"] if r["split"] != "train"}
    plant = NativeChunk(a.urdf)
    registry_file = a.collection/"protocol.json"
    registry = read(registry_file)
    receipt, kind = RECEIPTS[a.axis]
    if registry.get("reserve_schema") != kind or registry.get("joint_axis", 6) != a.axis:
        raise ValueError("Select the same physically registered actuator as the actual recovery trial")
    jr = a.axis-1
    pins = registry["inputs"] | fingerprints([a.manifest, a.urdf, registry_file, Path(__file__)])
    require_hashes(pins)
    rows, rgb, positions, motions = [], [], [], []
    rejected = Counter()
    for path in sorted(a.collection.glob("trials/*/verified_perturbed_to_tray.json")):
        doc = read(path)
        truth = doc[receipt]
        key = (doc["tree"], doc["site"])
        if (truth["schema"] != kind or key not in allowed or key[0] in held or doc["complete_route"] or
                len(doc["tray_witnesses"]) < 5 or truth["observed_min_rad"] < .020 or
                truth["end_rad"]-truth["start_rad"] < .12 or
                sha256(path.parent/"scene/vehicle.urdf") != pins[str(a.urdf)]):
            raise ValueError("Only complete original training-tree evidence may certify an axis recovery")
        source = Path(doc["episode"])
        signed = doc["signed"]
        require_hashes(signed)
        samples, side = map(index_frames, (source/"samples.jsonl", source/"side_lenses.jsonl"))
        for w in read_windows(source, HORIZON)[0]:
            t = w.stamp_ns
            if not truth["start_ns"] <= t <= truth["end_ns"]-EXECUTE_STEPS*PERIOD_NS or t not in side:
                continue
            state = recorded_state(w)
            future = [samples[t+step*PERIOD_NS] for step in range(1, HORIZON+1)]
            motor, targets = (np.asarray([x[k] for x in future]) for k in ("command_joints", "target"))
            if not witnessed_prefix(state, motor, plant.arm, jr):
                continue
            others = joined(samples[t], side[t], t)
            if others is None:
                continue
            if (not valid_fk(plant.arm, state[8:], state[:8]) or
                    not np.allclose(relative_actions(state[:8], targets), w.actions, rtol=0., atol=1.e-7) or
                    any(not age_allowed(x, "command_ns", MAX_CMD_AGE_NS) for x in future) or
                    any(not valid_fk(plant.arm, j[:6], p) or abs(j[6:].sum()-p[7]) > 1.e-7
                        for j,p in zip(motor, targets, strict=True))):
                raise ValueError("Require the exact original motor, encoder and four-camera epoch")
            if np.max(abs(motor[:, 6]-motor[:, 7])) > .0005:
                rejected["asymmetric gripper labels"] += 1
                continue
            aperture = motor[:, 6:].sum(axis=1)
            labeled = motor.copy()
            labeled[:, 6:] = .5*aperture[:, None]
            if not np.array_equal(labeled[:, 6:].sum(axis=1), aperture):
                raise ValueError("The original total aperture and six motor axes must stay unchanged")
            try:
                y = plant.encode(state[8:], labeled)
            except ValueError:
                rejected["native motion contract"] += 1
                continue
            wrist, center = w.tracks
            cameras = dict(center=center, left=source/others["left"], right=source/others["right"])
            if any(str(p) not in signed for p in (wrist, *cameras.values())):
                raise ValueError("Do not admit an unverified optical exposure")
            rgb.append(np.stack([packed_rgb(wrist), optics.project({k: packed_rgb(p) for k,p in cameras.items()})]))
            positions.append(state)
            motions.append(y)
            rows.append(dict(tree=key[0], site=key[1], time_ns=t, trace=str(path), joint=a.axis,
                start_rad=float(margin(state[8:], plant.arm, jr)),
                fourth_target_margin_rad=float(margin(motor[EXECUTE_STEPS-1], plant.arm, jr))))
        pins |= signed | fingerprints([path])
    trees = Counter(r["tree"] for r in rows)
    if len(trees) < 2 or len(rows) < 6:
        raise ValueError(f"At least two independent physical recoveries and six exact prefixes: {trees}; {rejected}")
    require_hashes(pins)
    a.output.mkdir(parents=True, exist_ok=False)
    arrays = a.output/"measured_recovery.npz"
    np.savez_compressed(arrays, images=np.stack(rgb), state=np.stack(positions), actions=np.stack(motions))
    save(a.output/"dataset.json", dict(schema=SCHEMA, joint=a.axis, rows=rows, trees=dict(trees),
        arrays=str(arrays), inputs=pins | fingerprints([arrays]), rejected=dict(rejected),
        scope="Only real causal four-camera recovery windows with verified opposed grip, detachment, and tray later. "
              "No new runtime policy inputs, constraints, or scene geometry."))
    print(json.dumps(dict(joint=a.axis, windows=len(rows), trees=dict(trees), rejected=dict(rejected))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "urdf", "collection", "output"):
        p.add_argument("--"+key, required=True, type=lambda s: Path(s).resolve())
    p.add_argument("--axis", type=int, choices=(4,6), required=True)
    export(p.parse_args())
