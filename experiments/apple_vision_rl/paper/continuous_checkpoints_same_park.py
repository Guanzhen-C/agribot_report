"""Compare policy trajectories only to a separately measured grip at the same park."""

import argparse
import json
from pathlib import Path

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .compare_sim_collision_probe import motion, sample_grip
from .continuous_orchard_live import limits
from .joint_stations import read, save


def compare(runs, teacher_path):
    teacher = teacher_path.parent
    proof = read(teacher_path)
    park = proof.get("park") or read(teacher / "physical_trial_plan.json")["park"]
    require_hashes(proof.get("signed", proof.get("inputs", {})))
    selected, evidence = [], [teacher_path]
    for root in runs:
        protocol_path, outcome_path = root / "protocol.json", root / "joint_state_trial.json"
        mission = root / "scene/rdk/mission.json"
        protocol, outcome = read(protocol_path), read(outcome_path)
        if (protocol["site"] != proof["site"]
                or not np.allclose(park, protocol["park"], rtol=0., atol=1.e-6)
                or protocol.get("moveit_collision_mode", "enforce") != "enforce"
                or protocol.get("checkpoint") != outcome["checkpoint"]):
            raise ValueError("Require the same original plant and no collision bypass")
        require_hashes(protocol["inputs"] | outcome["inputs"])
        tcp, grip, signed = sample_grip(teacher, read(mission)["pickup_stops"][0]["target_models"])
        trajectory, source = motion(root, tcp)
        last = next(path for path in reversed(source) if path.suffix == ".npz")
        urdf = root / "scene/vehicle.urdf"
        low, high, _ = limits(urdf)
        with np.load(last, allow_pickle=False) as record:
            q = record["joints"][:6]
        margins = np.minimum(q-low[:6], high[:6]-q)
        selected.append(dict(run=str(root), weights=outcome["checkpoint"], grip_witness=grip,
            actual_action_chunks=outcome["action_chunks_issued"], terminal_candidate_checks=read(source[-1])["kinematic"],
            joint_margin_rad=margins.tolist(), grasped=outcome["physically_gripped"], tray=outcome["stable_deposit"],
            motion=trajectory))
        evidence.extend([protocol_path, outcome_path, mission, urdf, *source, *signed])
    return dict(site=proof["site"], park=park, runs=selected, evidence=fingerprints(evidence),
        scope="Observed distance to one certified reference grip, never used for training or commands.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    resolved = lambda s: Path(s).resolve()
    for key in ("teacher", "output"):
        p.add_argument("--"+key, type=resolved, required=True)
    p.add_argument("--run", action="append", type=resolved, required=True)
    a = p.parse_args()
    result = compare(a.run, a.teacher)
    save(a.output, result)
    for row in result["runs"]:
        print(json.dumps(dict(site=result["site"], run=row["run"], issued=row["actual_action_chunks"],
                              closest_m=row["motion"]["nearest_distance_m"], axis_margin_rad=min(row["joint_margin_rad"]),
                              grasped=row["grasped"])), flush=True)
