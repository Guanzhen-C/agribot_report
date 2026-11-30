"""Merge new witnessed wrist recoveries with the original VLA-visited wrist corpus."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import build_wrist_reserve_demonstrations as existing, orchard_overview_panorama as optics
from .build_native_joint_labels import valid_fk
from .build_orchard_panorama import joined, packed_rgb
from .continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_CMD_AGE_NS, MAX_GAP_M, PERIOD_NS, relative_actions
from .continuous_dataset import age_allowed, read_windows, sha256
from .continuous_joint_observation import index_frames, recorded_state
from .native_joint_chunk import NativeChunk
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


RECOVERY = "original-physical-staged-sixth-axis-recovery-v1"


def append(a):
    prior, manifest = map(read, (a.wrist, a.manifest))
    if prior["schema"] != existing.SCHEMA or prior["inputs"].get(str(a.manifest)) != sha256(a.manifest):
        raise ValueError("Use the same frozen actor and original wrist corpus")
    pins = prior["inputs"] | fingerprints([a.wrist, a.manifest, a.urdf, Path(__file__)])
    require_hashes(pins)
    array = Path(prior["arrays"])
    if str(array) not in pins:
        raise ValueError("Original wrist data not signed")
    with np.load(array, allow_pickle=False) as f:
        x, s, y = [list(f[k]) for k in ("images", "state", "actions")]
    rows = prior["rows"].copy()
    held = {r["tree"] for r in manifest["rows"] if r["split"] != "train"}
    training = {(r["site"], r["tree"]) for r in manifest["rows"] if r["split"] == "train"}
    arm = NativeChunk(a.urdf)
    additions, rejected = Counter(), Counter()
    for proof in sorted(a.collection.glob("trials/*/verified_perturbed_to_tray.json")):
        d = read(proof)
        site, tree = d["site"], d["tree"]
        reserve = d["original_wrist_reserve"]
        if (reserve["schema"] != RECOVERY or (site, tree) not in training or tree in held or d["complete_route"] or
                reserve["observed_min_rad"] < .020 or reserve["end_rad"]-reserve["start_rad"] < .14 or
                sha256(proof.parent/"scene/vehicle.urdf") != pins[str(a.urdf)]):
            raise ValueError("Require a physical recovery and the original training plant and tree partition")
        inputs = d["signed"]
        require_hashes(inputs)
        tape = Path(d["episode"])
        by, side = map(index_frames, (tape/"samples.jsonl", tape/"side_lenses.jsonl"))
        for w in read_windows(tape, HORIZON)[0]:
            stamp = w.stamp_ns
            if (not reserve["start_ns"] <= stamp <= reserve["end_ns"]-EXECUTE_STEPS*PERIOD_NS or
                    stamp not in side):
                continue
            state = recorded_state(w)
            clearance = min(state[13]-arm.arm.lower[5], arm.arm.upper[5]-state[13])
            if not .020 <= clearance < .15 or state[7] < .82*MAX_GAP_M:
                continue
            future = [by[stamp+i*PERIOD_NS] for i in range(1, HORIZON+1)]
            motor, target = (np.asarray([k[p] for k in future]) for p in ("command_joints", "target"))
            if not existing.inward_window(state[13], motor[:, 5], arm.arm.lower[5], arm.arm.upper[5]):
                continue
            aperture = motor[:, 6:].sum(axis=1)
            if aperture[:EXECUTE_STEPS].min() < state[7]-.0006 or np.max(abs(motor[:, 6]-motor[:, 7])) > .0005:
                continue
            eyes = joined(by[stamp], side[stamp], stamp)
            if eyes is None:
                continue
            if (not valid_fk(arm.arm, state[8:], state[:8]) or
                    not np.allclose(relative_actions(state[:8], target), w.actions, rtol=0., atol=1.e-7) or
                    any(not age_allowed(f, "command_ns", MAX_CMD_AGE_NS) for f in future) or
                    any(not valid_fk(arm.arm, q[:6], p) or abs(q[6:].sum()-p[7]) > 1.e-7
                        for q,p in zip(motor, target, strict=True))):
                raise ValueError("Camera observations and wrist commands are not the same physical epoch")
            symmetric = motor.copy()
            symmetric[:, 6:] = .5*aperture[:, None]
            if not np.array_equal(symmetric[:, 6:].sum(1), aperture):
                raise ValueError("Do not change the true total gap or any of the six motor targets")
            try:
                native = arm.encode(state[8:], symmetric)
            except ValueError:
                rejected["native rate or exact actuator bounds"] += 1
                continue
            wrist, center = w.tracks
            cameras = dict(center=center, left=tape/eyes["left"], right=tape/eyes["right"])
            if any(str(p) not in inputs for p in (wrist, *cameras.values())):
                raise ValueError("The original four recorded frames must be signed")
            x.append(np.stack([packed_rgb(wrist), optics.project({k: packed_rgb(v) for k,v in cameras.items()})]))
            s.append(state)
            y.append(native)
            rows.append(dict(tree=tree, site=site, episode=proof.parent.name, stage="approach_recovery",
                time_ns=stamp, wrist_reserve_rad=float(clearance), proof=str(proof), staged_initialization=True))
            additions[tree] += 1
        pins |= inputs | fingerprints([proof])
    if len(additions) < 2 or sum(additions.values()) < 6:
        raise ValueError(f"At least two new physically verified trees and six signed windows: {additions}, {rejected}")
    require_hashes(pins)
    a.output.mkdir(parents=True, exist_ok=False)
    output = a.output/"combined_original_wrist_demos.npz"
    np.savez_compressed(output, images=np.stack(x), state=np.stack(s), actions=np.stack(y))
    save(a.output/"dataset.json", prior | dict(arrays=str(output), rows=rows,
        inputs=pins | fingerprints([output]), windows=dict(Counter(r["episode"] for r in rows)),
        additional_physical_trees=dict(additions), rejected=dict(rejected),
        scope="Only measured original-orchard wrist-trajectories. Initialization is staged for new teachers "
              "and never used at runtime. Additional cases all verify opposed hold, break and stable tray."))
    print(json.dumps(dict(windows=len(rows), additional=dict(additions), rejected=dict(rejected))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("collection", "wrist", "manifest", "urdf", "output"):
        p.add_argument("--"+key, required=True, type=lambda s: Path(s).resolve())
    append(p.parse_args())
