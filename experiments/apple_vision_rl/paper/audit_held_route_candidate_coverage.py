"""Check whether the original native candidate bank offered an unchosen approach."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_chunk import EXECUTE_STEPS, HORIZON, integrate
from ..native_joint_chunk import NativeChunk
from ..native_joint_policy_wire import check_certificate
from .approach_capture import fingerprints, require_hashes
from .audit_orchard_approach_progress import registered_point
from .joint_stations import read, save


APPROACH_M = .010
ALIGN_DEG = 7.
CLOSE_M = .065
JAW_M = .008


def useful(earlier, later):
    d, angle, width = later
    return (d >= CLOSE_M and width >= JAW_M and
            (earlier[0]-d >= APPROACH_M or (earlier[0]-d >= -.003 and earlier[1]-angle >= ALIGN_DEG)))


def error_vector(tcp, target, pinch):
    q = Rotation.from_quat(tcp[..., 3:7])
    side = np.abs(q.apply([0., 1., 0.])@pinch)
    return np.stack((np.linalg.norm(tcp[..., :3]-target, axis=-1),
                     np.degrees(np.arccos(np.clip(side, 0., 1.))), tcp[..., 7]), axis=-1)


def inspect_batch(path, plant, target, pinch):
    stem = path.name.removesuffix("_candidates.json")
    packet, command = [path.with_name(stem+k) for k in (".npz", ".json")]
    batch, cmd = map(read, (path, command))
    timing = {r["candidate"]: r for r in batch["kinematic"]}
    collision = {r["candidate"]: r for r in batch["collision"]}
    proposed = np.asarray(batch["actions_before_dispatch"])
    native = batch["native_joints"]
    with np.load(packet, allow_pickle=False) as f:
        measured, q = f["measured"], f["joints"][:6]
        stamp = int(f["sampled_ns"])
    if (stamp != batch["joint_observation"]["stamp_ns"] or stamp != cmd["stamp_ns"] or
            list(q) != batch["joint_observation"]["arm_positions_rad"] or
            proposed.shape != (batch["count"], HORIZON, 7) or len(native) != len(proposed) or
            set(timing) != set(range(len(proposed))) or not set(collision) <= set(timing)):
        raise ValueError("Use all original model samples from their causal measured frame")
    starts = error_vector(measured, target, pinch)
    forecasts = []
    for pose, actions in zip(native, proposed, strict=True):
        check_certificate(plant, np.r_[measured, q], actions, pose)
        forecasts.append(error_vector(integrate(measured, actions)[:EXECUTE_STEPS], target, pinch))
    selected = batch["selected"]
    sent = None
    if cmd["issued"]:
        if type(selected) is not int or not np.array_equal(proposed[selected], cmd["actions"]):
            raise ValueError("The selected VLA action was not sent unmodified")
        sent_steps = len(cmd["execution"]["segments"])
        if not 1 <= sent_steps <= collision[selected]["collision_checked_segments"] <= EXECUTE_STEPS:
            raise ValueError("Executed segment count exceeded the original collision certificate")
        sent = forecasts[selected][sent_steps-1]
    elif selected is not None:
        raise ValueError("An unpublished sample cannot count as selected in a finished rollout")
    tally = Counter(banks=1, raw_samples=len(proposed), actual_publications=int(sent is not None))
    alternatives = []
    for i, curve in enumerate(forecasts):
        timed = timing[i].get("timed_segments", 0)
        checked = collision.get(i, {})
        certified = checked.get("collision_checked_segments", 0)
        if not 0 <= certified <= timed <= EXECUTE_STEPS:
            raise ValueError("A candidate has contradictory native feasibility evidence")
        plausible = timed if timing[i].get("guard_admitted", False) else 0
        near = (curve[:, 0] <= CLOSE_M) & (curve[:, 2] <= JAW_M) & (curve[:, 1] <= 25.)
        tally["raw_close_and_aligned"] += int(near.any())
        tally["reserve_eligible_close_and_aligned"] += int(near[:plausible].any())
        tally["certified_close_and_aligned"] += int(near[:certified].any())
        if plausible and useful(starts, curve[plausible-1]):
            tally["useful_reserve_eligible"] += 1
        if not (sent is not None and i != selected and plausible >= sent_steps and
                useful(sent, curve[sent_steps-1])):
            continue
        status = ("certified" if certified >= sent_steps else
                  "refused_or_shortened" if checked.get("collision_queried") else "not_collision_tested")
        alternatives.append(dict(candidate=i, collision=status, predicted=curve[sent_steps-1].tolist()))
    tally["published_useful_from_start"] += int(sent is not None and useful(starts, sent))
    for status in ("certified", "refused_or_shortened", "not_collision_tested"):
        tally["frames_with_better_"+status] += int(any(r["collision"] == status for r in alternatives))
    return dict(stamp_ns=stamp, source=str(path), measured=starts.tolist(),
                chosen=sent.tolist() if sent is not None else None, better_alternatives=alternatives,
                counts=dict(tally)), fingerprints([path, packet, command])


def run(a):
    aligned = read(a.alignment)
    pins = aligned["inputs"] | fingerprints([a.alignment, Path(__file__)])
    require_hashes(pins)
    site, old = aligned["site"], aligned["teacher"]
    results = []
    for comparison in aligned["comparisons"]:
        source = Path(comparison["run"])
        case = source/"episodes"/site
        terminal, urdf = case/"route_stop_result.json", source/"scene/vehicle.urdf"
        base = read(terminal)["parked_base_in_world"]
        target = registered_point(old["tcp"][:3], old["base"], base)
        rotation = Rotation.from_quat(base[3:]).inv()*Rotation.from_quat(old["base"][3:])*Rotation.from_quat(old["tcp"][3:])
        plant = NativeChunk(urdf)
        pins |= fingerprints([terminal, urdf])
        counts = Counter()
        batches = []
        for path in sorted([*case.glob("chunk_????_candidates.json"),
                            *case.glob("resampling/chunk_????/chunk_????_candidates.json")]):
            row, raw = inspect_batch(path, plant, target, rotation.apply([0., 1., 0.]))
            counts.update(row["counts"])
            pins |= raw
            batches.append(row)
        if (counts["actual_publications"] != comparison["issued"] or not batches or
                len({r["stamp_ns"] for r in batches}) != len(batches)):
            raise ValueError("Missing or repeated original decision batches")
        results.append(dict(run=str(source), counts=dict(counts),
                            batches=sorted(batches, key=lambda b: b["stamp_ns"])))
    require_hashes(pins)
    save(a.output, dict(site=site, inputs=pins, results=results,
         scope="Read-only counterfactual against witnessed geometry. Unknown collision status is never a success."))
    print(json.dumps([r["counts"] for r in results]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("alignment", "output"):
        p.add_argument("--"+key, type=lambda s: Path(s).resolve(), required=True)
    run(p.parse_args())
