"""Recompute matched parked Gazebo results from the actual signed trial records."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from ..continuous_chunk import ACTION_DIM, HORIZON
from ..continuous_joint_observation import MODES, JointLayout, live_state
from .approach_capture import fingerprints, require_hashes
from .continuous_joint_live import receipt
from .joint_stations import read, save


def last_candidate(root, layout):
    files = sorted(root.glob("chunk_????_candidates.json"))
    if not files:
        raise ValueError(f"No actual policy decisions to compare in {root}")
    path = files[-1]
    decision = read(path)
    observation = decision["joint_observation"]
    raw = root / path.name.replace("_candidates.json", ".npz")
    with np.load(raw, allow_pickle=False) as frame:
        measured = live_state(int(frame["sampled_ns"]), int(frame["joint_ns"]), frame["camera_ns"].tolist(),
                              frame["measured"], frame["joints"])
        if (int(frame["sampled_ns"]) != observation["stamp_ns"] or int(frame["joint_ns"]) != observation["feedback_ns"]
                or frame["camera_ns"].tolist() != observation["camera_ns"]
                or measured[8:].tolist() != observation["arm_positions_rad"]):
            raise ValueError("Final measured decision does not match its raw image/feedback archive")
    margin = np.minimum(measured[8:] - layout.lower, np.asarray(layout.upper) - measured[8:])
    nearest = int(np.argmin(margin))
    failures = Counter(row["rejected"].split(" for [")[0] for row in decision["kinematic"] if row.get("rejected"))
    collision = Counter(row["rejected"] for row in decision["collision"] if row.get("rejected"))
    result = dict(archive=str(raw), decision=str(path), choice=decision["selected"],
                  nearest_joint=layout.document()["names"][nearest], nearest_margin_rad=float(margin[nearest]),
                  joint_5_rad=float(measured[12]), joint_5_margin_rad=float(margin[4]),
                  kinematic_denials=dict(failures), collision_denials=dict(collision))
    return result, [raw]


def compare(fit_path, directory, apples):
    fit = read(fit_path)
    paths = [fit_path]
    rows = []
    verified_weights = {v["weights"]: v["weights_sha256"] for v in fit["results"].values()}
    require_hashes(verified_weights)
    for apple in apples:
        pair = {}
        for mode in MODES:
            root = directory / f"{apple}_{mode}"
            proof = root / "joint_state_trial.json"
            report = read(proof)
            expected = fit["results"][mode]
            protocol = read(root / "protocol.json")
            if (report["site"], report["mode"], report["checkpoint"], protocol["input_contract"]) != (
                    f"background_{apple}", mode, expected["weights"], expected["input_contract"]):
                raise ValueError("The paired trial did not use the registered model, inputs and original apple")
            if protocol["inputs"][report["checkpoint"]] != expected["weights_sha256"]:
                raise ValueError("The recorded worker and the fitted checkpoint differ")
            require_hashes(report["inputs"])
            audited = receipt(root)
            if audited != {k: v for k, v in report.items() if k != "inputs"}:
                raise ValueError("The outcome must be reproducible from the raw Gazebo files")
            layout = JointLayout.from_document(expected["input_contract"]["layout"])
            final, raw = last_candidate(root, layout)
            paths.extend([proof, root / "stem_trace.jsonl", *raw])
            pair[mode] = audited | dict(last_candidate=final)
        control, treatment = (pair[mode] for mode in MODES)
        if control["park"] != treatment["park"]:
            raise ValueError("Both policies must start at the same witnessed original orchard park")
        rows.append(dict(apple=apple, park=control["park"], trials=pair))
    return dict(action_shape=[HORIZON, ACTION_DIM], pairs=rows, inputs=fingerprints(paths) | verified_weights,
                scope="One parked software run per model and held apple. No hardware or generalization claim.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fit", type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--trials", type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--apple", type=int, nargs="+", required=True)
    a = p.parse_args()
    if len(set(a.apple)) != len(a.apple):
        p.error("Use distinct held apples")
    suffix = "_".join(map(str, a.apple))
    save(a.trials / f"paired_gazebo_{suffix}.json", compare(a.fit, a.trials, a.apple))
