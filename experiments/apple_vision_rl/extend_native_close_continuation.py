"""Add verified archival orchard views to the partially closed action data."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import export_native_close_continuation as close
from .continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_CMD_AGE_NS, PERIOD_NS, relative_actions
from .continuous_dataset import age_allowed, read_windows, sha256
from .continuous_joint_observation import recorded_state
from .native_joint_chunk import NativeChunk
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save
from .project_verified_jaw_closure import physical_witness


def append(a):
    manifest, original, roster = map(read, (a.manifest, a.base, a.admission))
    if original["schema"] != close.SCHEMA or any(
            original["inputs"].get(str(p)) != sha256(p) for p in (a.manifest, a.urdf)):
        raise ValueError("The source continuation data must belong to the same frozen trees and arm")
    blocked = {r["tree"] for r in manifest["rows"] if r["split"] != "train"}
    allowed = {(r["tree"], r["site"]) for r in manifest["rows"] if r["split"] == "train"}
    pins = original["inputs"] | roster["inputs"] | fingerprints([a.base, a.manifest, a.admission, a.urdf, Path(__file__)])
    require_hashes(pins)
    old = Path(original["arrays"])
    if str(old) not in pins:
        raise ValueError("The original examples must be signed")
    with np.load(old, allow_pickle=False) as f:
        rgb, positions, actions = [list(f[k]) for k in ("images", "state", "actions")]
    rows = original["rows"].copy()
    new = Counter()
    skipped = Counter()
    visited = set()
    plant = NativeChunk(a.urdf)
    for entry in roster["recordings"]:
        site, tree = entry["site"], entry["tree"]
        if tree in blocked or (tree, site) not in allowed or entry.get("physical_scope", "complete") != "complete":
            continue
        tape = Path(entry["recording"])
        if tape in visited:
            continue
        visited.add(tape)
        proof = read(Path(entry["proof"]))
        if len(proof["tray_witnesses"]) < 5 or sha256(tape.parents[1]/"scene/vehicle.urdf") != pins[str(a.urdf)]:
            raise ValueError("Only unchanged, fully verified physical records may extend the continuation data")
        samples, side, grip, _, signed, proof_path = physical_witness(tape.parents[1], entry)
        picked = read(tape.parents[1]/"physical_pick.json")
        if grip != round(picked["grip"]["sim_s"]*1.e9) or proof["break_sim_s"] != picked["break_event"]["sim_s"]:
            raise ValueError("The physical closure and release evidence describe different episodes")
        authorized = signed | roster["inputs"]
        for w in read_windows(tape, HORIZON)[0]:
            t = w.stamp_ns
            if not grip-1_200_000_000 <= t < grip-20_000_000:
                continue
            state = recorded_state(w)
            future = [samples[t+j*PERIOD_NS] for j in range(1, HORIZON+1)]
            motor = np.asarray([r["command_joints"] for r in future])
            label = close.continuation(state[7], motor)
            if label is None:
                continue
            match = close.joined(samples[t], side[t], t) if t in side else None
            if match is None:
                skipped["missing synchronized four-camera frame"] += 1
                continue
            goals = np.asarray([r["target"] for r in future])
            if (not close.valid_fk(plant.arm, state[8:], state[:8]) or
                    not np.allclose(relative_actions(state[:8], goals), w.actions, rtol=0., atol=1.e-7) or
                    any(not age_allowed(r, "command_ns", MAX_CMD_AGE_NS) for r in future) or
                    any(abs(q[6:].sum()-g[7]) > 1.e-7 or not close.valid_fk(plant.arm, q[:6], g)
                        for q, g in zip(motor, goals, strict=True))):
                raise ValueError("Cannot pair a live exposure with different recorded motor commands")
            try:
                action = plant.encode(state[8:], label)
            except ValueError:
                skipped["incompatible native rate"] += 1
                continue
            wrist, center = w.tracks
            cameras = dict(center=center, left=tape/match["left"], right=tape/match["right"])
            if any(str(p) not in authorized for p in (wrist, *cameras.values(), tape/"side_lenses.jsonl")):
                skipped["missing signed camera or synchronization record"] += 1
                continue
            rgb.append(np.stack([close.packed_rgb(wrist), close.optics.project({
                k: close.packed_rgb(p) for k, p in cameras.items()})]))
            positions.append(state)
            actions.append(action)
            rows.append(dict(tree=tree, site=site, proof=str(proof_path), time_ns=t, feedback_gap_m=float(state[7]),
                             gap_after_four_m=float(label[EXECUTE_STEPS-1, 6:].sum()),
                             evidence="native established opposed hold and verified detachment and tray"))
            new[tree] += 1
            pins |= signed | fingerprints([proof_path, tape.parents[1]/"physical_pick.json"])
    counts = Counter(r["tree"] for r in rows)
    if len(new) < 4 or sum(new.values()) < 16 or len(counts) < 6:
        raise ValueError(f"Too few independent physical continuation samples: {new}, rejected {skipped}")
    require_hashes(pins)
    a.output.mkdir(parents=True, exist_ok=False)
    bank = a.output/"observed_continuation.npz"
    np.savez_compressed(bank, images=np.stack(rgb), state=np.stack(positions), actions=np.stack(actions))
    save(a.output/"dataset.json", original | dict(rows=rows, trees=dict(counts), added=dict(new), skipped=dict(skipped),
         arrays=str(bank), inputs=pins | fingerprints([bank]),
         scope="Original training trees. Half-closure motor labels verified against real image and joint packets, "
               "native opposed grip and stable tray. The historical control mode is not a runtime input."))
    print(json.dumps(dict(windows=len(rows), trees=dict(counts), added=dict(new), skipped=dict(skipped))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "urdf", "base", "admission", "output"):
        p.add_argument("--"+key, type=lambda s: Path(s).resolve(), required=True)
    append(p.parse_args())
