"""Add executed recovery actions without treating them as successful fruit picks."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import build_coordinate_free_orchard as builder
from .continuous_chunk import EXECUTE_STEPS, HORIZON, PERIOD_NS
from .continuous_dataset import read_windows, sha256
from .continuous_joint_observation import recorded_state
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


def in_recovery(window, begin, complete):
    """Require the entire target block to belong to the correction, not staging or stow."""
    if not begin - 350_000_000 <= window.stamp_ns or window.stamp_ns + HORIZON*PERIOD_NS > complete:
        return None
    first = window.actions[:EXECUTE_STEPS]
    if np.linalg.norm(first[:, :3].sum(0)) < .003 and np.linalg.norm(first[:, 3:6].sum(0)) < .012:
        return None
    return "correction_onset" if window.stamp_ns < begin + 2_200_000_000 else "correction_motion"


def clips(proof, inventory, registry):
    root = proof.parent
    registered = root/"registered.json"
    frozen, receipt = read(registered), read(proof)
    site = frozen["site"]
    tree = inventory[site]
    holdout = set(registry["held_trees"]) | {114}
    if builder.split(tree, holdout, set(registry["route_validation_trees"])) != "train":
        raise ValueError("A validation or held tree must not supply corrective actions")
    pins = receipt["inputs"]
    if not frozen["inputs"] or any(pins.get(path) != digest for path, digest in frozen["inputs"].items()):
        raise ValueError("Corrective capture and its independently registered sources differ")
    require_hashes(pins)
    raw, harvest = root/"stem_trace.jsonl", root/"harvest.json"
    if any(row.get("event") == "break" for row in map(json.loads, raw.read_text().splitlines())):
        raise ValueError("A correction-only trial must not use a fruit that already detached")
    events = read(harvest)["events"]
    used, accepted, summary = set(), [], []
    evidence = fingerprints([registered, proof, raw, harvest, Path(__file__)])
    for case in receipt["cases"]:
        if case["status"] != "captured":
            continue
        begin, complete, episode = case["began_ns"], case["completed_ns"], case["episode"]
        if (Path(episode).name != episode or not episode.startswith(site+"_recovery_") or episode in used
                or not type(begin) is type(complete) is int or not 0 < begin < complete
                or case["goal_position_error_m"] > .012 or case["goal_orientation_error_rad"] > .06
                or case["improvement_m"] < .05):
            raise ValueError("Wrong correction identity, timing or measured trajectory endpoint")
        began = [e["sim_time"] for e in events if e["event"] == "recorded_recovery_began"
                 and e["original_frontier"] == case["source"]]
        finished = [e["sim_time"] for e in events if e["event"] == "recorded_recovery_finished" and e["episode"] == episode]
        if (len(began) != 1 or len(finished) != 1 or abs(began[0] - begin/1e9) > .12
                or not complete/1e9 <= finished[0] <= complete/1e9 + 2.2):
            raise ValueError("The correction is not corroborated by the recorded simulator events")
        restaged = root/"episodes"/episode/"restaged_observation.npz"
        source = Path(case["source"])
        if str(source) not in pins:
            raise ValueError("Missing signature of the actual VLA-visited source pose")
        with np.load(source, allow_pickle=False) as original, np.load(restaged, allow_pickle=False) as actual:
            q, q0 = actual["joints"], original["joints"]
            if (not np.array_equal(q0, case["source_joints"]) or not np.array_equal(q, case["actual_start_joints"])
                    or q.shape != (8,) or int(original["sampled_ns"]) != case["original_stamp_ns"]
                    or not 0 < begin - int(actual["sampled_ns"]) <= 900_000_000
                    or np.max(np.abs(q[:6]-q0[:6])) > .018 or abs(q[-2:].sum()-q0[-2:].sum()) > .0025):
                raise ValueError("Staging did not reproduce the real policy's measured start")
        tape = root/"continuous"/episode
        meta, samples = tape/"recording.json", tape/"samples.jsonl"
        registration = read(meta)
        if not registration["terminal_hold_observed"] or Path(registration["source"]) != root:
            raise ValueError("The certified camera tape belongs to another run")
        permitted = []
        for window in read_windows(tape,HORIZON)[0]:
            label = in_recovery(window, begin, complete)
            if label is None:
                continue
            try:
                recorded_state(window)
            except ValueError:
                continue
            permitted.append((window, label))
        if not permitted:
            raise ValueError("No revalidated recorded correction windows are usable")
        required = (meta, samples, *(p for w, _ in permitted for p in w.tracks))
        if any(str(p.resolve()) not in pins for p in required):
            raise ValueError("A window depends on an unsigned recording or image")
        used.add(episode)
        evidence |= fingerprints([restaged, source])
        accepted.append((site,tree,proof,permitted,"correction_only"))
        summary.append(dict(site=site,tree=tree,episode=episode,windows=len(permitted),
                            first_pose_source=str(source),successfully_picked=False))
    return accepted, summary, evidence


def build(a):
    registry, inventory = read(a.protocol), {r["site"]:r["tree"] for r in read(a.inventory)["rows"]}
    added, accepted = [], []
    evidence = fingerprints([a.protocol, a.inventory, Path(__file__)])
    for source in a.correction:
        rows, descriptions, witnesses = clips(source, inventory, registry)
        added.extend(rows)
        accepted.extend(descriptions)
        evidence |= witnesses
    if not added:
        raise ValueError("No independently observed recovery is eligible")
    require_hashes(evidence)
    original = builder.catalog

    def augmented(*args):
        rows, excluded = original(*args)
        return rows+added, excluded

    with patch.object(builder, "catalog", augmented):
        builder.build(a)
    manifest = a.output/"manifest.json"
    rows = [r for r in read(manifest)["rows"] if r["scope"]=="correction_only"]
    if not rows or any(r["split"]!="train" for r in rows):
        raise RuntimeError("The actual learner bundle excluded or leaked the correction data")
    save(a.output/"correction_admission.json", dict(recordings=accepted, count=len(rows), manifest_sha256=sha256(manifest),
        path_scope="Local evidence only, not model input", inputs=evidence))
    print(json.dumps(dict(correction_recordings=len(accepted),correction_windows=len(rows))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    resolved = lambda s: Path(s).resolve()
    for key in ("scan","protocol","inventory","output"):
        p.add_argument("--"+key,type=resolved,required=True)
    p.add_argument("--partial-proof",type=resolved,action="append",default=[])
    p.add_argument("--correction",type=resolved,action="append",required=True)
    p.add_argument("--physical-launch",action="store_true")
    build(p.parse_args())
