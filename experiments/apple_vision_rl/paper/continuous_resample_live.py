"""Try several batches of unmodified VLA actions when the native guards reject all eight."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_joint_observation import MODES
from ..parked_scene import FINGERS, JOINTS
from . import continuous_feasible_ensemble as ensemble, continuous_orchard_live as live
from . import continuous_retimed_live as retimed, continuous_sim_collision_probe as diagnostics
from .approach_capture import fingerprints
from .joint_stations import read, save


def bounded_resample(predict, compile, limit):
    size = ensemble.CANDIDATES
    if limit < size or limit > 32 or limit % size:
        raise ValueError("Use a bounded sequence of complete VLA batches")
    rows = []
    summary = {"kinematic": [], "collision": [], "batches": []}
    for offset in range(0, limit, size):
        block = np.stack([predict() for _ in range(size)])
        index, report = ensemble.select(block, compile)
        rows.extend(block.tolist())
        for key in ("kinematic", "collision"):
            summary[key].extend(r | {"candidate": offset + r["candidate"]} for r in report[key])
        selected = None if index is None else offset+index
        summary["batches"].append(dict(begin=offset, end=offset+size, selected=selected))
        if index is not None:
            return block[index], dict(selected=selected, count=len(rows), actions_before_dispatch=rows, **summary)
    return None, dict(selected=None, count=len(rows), actions_before_dispatch=rows, **summary)


def adaptive_run(args):
    dispatch, write = live.dispatch, live.save

    def sampled(arm, plant, predict, bounds, previous, record):
        from moveit_msgs.srv import GetStateValidity

        def choose(views, anchor, instruction):
            now = arm.get_clock().now().nanoseconds
            q = np.array([arm.joints[n] for n in JOINTS+FINGERS])

            def valid(row):
                request = GetStateValidity.Request(robot_state=arm.state(row), group_name="arm")
                return arm.call("/check_state_validity", GetStateValidity, request, timeout=3.).valid

            def compile(actions, native_collision):
                return ensemble.compile_timed_prefix(anchor, actions, now, now, q, *bounds,
                    lambda p, r, seed: plant.solve(p, Rotation.from_quat(r), seed),
                    valid if native_collision else lambda _: True, plant.pose)

            action, details = bounded_resample(lambda:predict(views, anchor, instruction), compile, args.candidates)
            write(record.with_name(record.stem+"_candidates.json"), details)
            if action is None:
                raise RuntimeError("All original and resampled VLA candidates failed the native guards")
            return action

        return dispatch(arm, plant, choose, bounds, previous, record)

    def protocol(path, doc):
        if path.name == "protocol.json":
            doc |= dict(inputs=doc["inputs"] | fingerprints([Path(__file__), Path(ensemble.__file__)]),
                        candidate_count=ensemble.CANDIDATES, maximum_candidate_count=args.candidates,
                        candidate_selection="Additional unmodified model samples only after the earlier full batch failed.")
        return write(path, doc)

    with patch.object(live, "dispatch", sampled), patch.object(live,"save",protocol):
        retimed.run(args)


def run(args):
    args.collision_mode = diagnostics.ENFORCE
    with patch.object(ensemble, "run", adaptive_run):
        diagnostics.run(args)
    records = sorted(args.output.glob("chunk_????_moveit_validity.json"))
    rows = [row for p in records for row in read(p)["invalid"]]
    pairs = Counter(" / ".join(sorted((c["body_1"],c["body_2"]))) for row in rows for c in row["contact_pairs"])
    if any(r["collision_veto_skipped"] for r in rows):
        raise RuntimeError("Invalid collision bypass in an enforcement-only trial")
    candidates = sorted(args.output.glob("chunk_????_candidates.json"))
    docs = [read(p) for p in candidates]
    rescued = sum(isinstance(r["selected"],int) and r["selected"] >= ensemble.CANDIDATES for r in docs)
    save(args.output/"resampling_audit.json", dict(rescued_batches=rescued, collisions=dict(pairs),
        rejections=len(rows), inputs=fingerprints([*records,*candidates,args.output/"joint_state_trial.json"])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reference","bench","fit","fixed-plugin","output"):
        p.add_argument("--"+name,type=lambda v:Path(v).resolve(),required=True)
    p.add_argument("--mode",choices=MODES,required=True)
    p.add_argument("--chunks",type=int,choices=range(1,129),default=128)
    p.add_argument("--candidates",type=int,choices=(8,16,24,32),default=32)
    run(p.parse_args())
