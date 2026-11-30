"""Locate the failure relative to one measured successful grip at the same orchard park."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


def json_lines(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


def sample_grip(teacher, models):
    trace = teacher / "stem_trace.jsonl"
    target, = models
    events = [e for e in json_lines(trace) if e.get("fruit") == target]
    grip = next(e for e in events if e["event"] == "established_grip")
    detached = next(e for e in events if e["event"] == "break" and e["left"] and e["right"])
    opened = next(e for e in events if e["event"] == "opened_grip" and e["stem_broken"])
    if not grip["sim_s"] < detached["sim_s"] < opened["sim_s"]:
        raise ValueError("The reference must have physically grasped and detached the original apple")
    tape, = (teacher / "continuous").glob("background_*/samples.jsonl")
    frame = min(json_lines(tape), key=lambda r: abs(r["t_ns"] / 1.e9 - grip["sim_s"]))
    if abs(frame["t_ns"] / 1.e9 - grip["sim_s"]) > .101:
        raise ValueError("No measured reference pose close to the paired contact event")
    return np.asarray(frame["measured"]), dict(event=grip, record_ns=frame["t_ns"],
        xyz_m=frame["measured"][:3], xyzw=frame["measured"][3:7], jaw_m=frame["measured"][7],
        recording=str(tape), stem_trace=str(trace)), [trace, tape]


def motion(root, reference):
    paths = sorted(root.glob("chunk_????.npz"))
    if not paths:
        raise ValueError("No actor states captured")
    poses = []
    for path in paths:
        with np.load(path, allow_pickle=False) as frame:
            poses.append(frame["measured"])
    poses = np.stack(poses)
    distance = np.linalg.norm(poses[:, :3] - reference[:3], axis=1)
    orientation = Rotation.from_quat(reference[3:7]).inv()
    index = int(np.argmin(distance))
    terminal = paths[-1].with_name(paths[-1].stem + "_candidates.json")
    first_positions = poses[-1, :3] + np.asarray(read(terminal)["actions_before_dispatch"])[:, 0, :3]
    return dict(observations=len(paths), nearest_frame=str(paths[index]), nearest_distance_m=float(distance[index]),
                angle_at_nearest_deg=float(np.rad2deg((Rotation.from_quat(poses[index, 3:7]) * orientation).magnitude())),
                nearest_xyz_m=poses[index, :3].tolist(), nearest_jaw_m=float(poses[index, 7]),
                terminal_xyz_m=poses[-1, :3].tolist(), terminal_distance_m=float(distance[-1]),
                terminal_first_requested_xyz_m=first_positions.tolist()), [*paths, terminal]


def compare(baseline, observe, teacher, teacher_park, teacher_proof):
    base, probe, plan, proof = (read(path) for path in (baseline / "protocol.json", observe / "protocol.json",
                                                       teacher_park, teacher_proof))
    if not base["site"] == probe["site"] == plan["site"] == proof["site"]:
        raise ValueError("All evidence must refer to the exact same orchard apple")
    if not base["park"] == probe["park"] == plan["park"]:
        raise ValueError("Cannot compare poses across a different parking pose")
    for key in ("input_contract", "checkpoint"):
        if base[key] != probe[key]:
            raise ValueError("The active VLA checkpoint and inputs must stay fixed")
    checkpoint = base["checkpoint"]
    if base["inputs"][checkpoint] != probe["inputs"][checkpoint] or probe["moveit_collision_mode"] != "observe_only":
        raise ValueError("Expected only a switch from collision veto to observation")
    require_hashes(proof.get("inputs", proof.get("signed", {})))
    require_hashes({checkpoint: base["inputs"][checkpoint]})
    targets = [(root / "scene/rdk/mission.json") for root in (baseline, observe)]
    rows = [read(path)["pickup_stops"][0] for path in targets]
    if rows[0] != rows[1]:
        raise ValueError("The original simulator target changed")
    reference, grip, training = sample_grip(teacher, rows[0]["target_models"])
    strict, strict_raw = motion(baseline, reference)
    observe_only, observe_raw = motion(observe, reference)
    evidence = [baseline / "protocol.json", observe / "protocol.json", teacher_park, teacher_proof,
                baseline / "joint_state_trial.json", observe / "collision_diagnostic.json", *targets]
    return dict(site=base["site"], park=base["park"], measured_grip_example=grip, strict=strict, observe_only=observe_only,
                scope="Distance to a particular measured successful grip, not a claim that no other grip is possible.",
                inputs=fingerprints([*evidence, *training, *strict_raw, *observe_raw]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "observe", "teacher", "teacher-park", "teacher-proof", "output"):
        p.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    a = p.parse_args()
    save(a.output, compare(a.baseline, a.observe, a.teacher, a.teacher_park, a.teacher_proof))
