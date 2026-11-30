"""Enroll physically driven open-jaw deviations for the offline custody teacher."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from . import register_driven_empty_pinch_recovery as driven
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read


SCHEMA = "original-driven-measured-open-approach-errors-v1"
MIN_TIME_NS, MAX_TIME_NS = 300_000_000, 2_500_000_000


def choose(rows, plant, stem, attitude, limit):
    if limit not in (1,2):
        raise ValueError("Choose at most one measured deviation of each kind per tree")
    ordered = sorted(rows,key=lambda r:r["stamp"])
    if any(a["stamp"] >= b["stamp"] for a,b in zip(ordered,ordered[1:])):
        raise ValueError("One actual packet per increasing sampled epoch")
    pinch = attitude.apply([0.,1.,0.])
    options = {k:[] for k in ("open_drift", "open_misalignment")}
    for now,after in zip(ordered,ordered[1:]):
        q,tcp = now["joints"],now["tcp"]
        newer = after["tcp"]
        interval = after["stamp"]-now["stamp"]
        if (not MIN_TIME_NS <= interval <= MAX_TIME_NS or min(tcp[7],newer[7]) < driven.recovery.OPEN_JAW or
                abs(q[-2]-q[-1]) > .002 or np.min(q[-2:]) < .006 or
                np.any(q[:6] < plant.lower+.024) or np.any(q[:6] > plant.upper-.024) or
                np.max(abs(q[:6]-driven.stock.STOW[:6])) < .24):
            continue
        d,heading,wrist = driven.visited.bearing(tcp,stem)
        d1 = float(np.linalg.norm(newer[:3]-stem))
        axis = Rotation.from_quat(tcp[3:7]).apply([0.,1.,0.])
        angle = float(np.rad2deg(np.arccos(np.clip(abs(axis@pinch),0.,1.))))
        labels = []
        if .135 <= d <= .45 and d1-d >= .006 and (not wrist or angle >= 32.):
            labels.append(("open_drift",abs(d-.23)-.45*min(.04,d1-d)))
        if .072 <= d <= .235 and angle >= 32. and d1 >= d-.006:
            labels.append(("open_misalignment",abs(d-.145)+.0004*abs(angle-58.)))
        for name,cost in labels:
            candidate = now | dict(distance=float(d),heading=float(heading),jaw_axis_error_deg=angle,
                inside_frustum=bool(wrist),role=name,after_stamp=after["stamp"],after_distance=d1,
                after_packet=str(after["raw"]))
            options[name].append((cost,candidate))
    selected = []
    for pool in options.values():
        for _,row in sorted(pool,key=lambda x:(x[0],x[1]["stamp"])):
            if any(abs(row["stamp"]-prior["stamp"]) < 800_000_000 or
                   np.max(abs(row["joints"][:6]-prior["joints"][:6])) < .15 for prior in selected):
                continue
            selected.append(row)
            break
        if len(selected) == limit:
            break
    return selected


def run(a):
    # Reuse the signed driven archive, matching park, causal RGB and actuator validation here.
    # This flag makes that reader expose open frames; no perturbation is allowed in the output.
    a.include_perturbations = True
    selected = {}
    save = driven.save

    def selection(rows,plant,target,attitude,limit):
        found = choose(rows,plant,target,attitude,limit)
        selected.update({str(x["raw"]):x for x in found})
        return found

    def signed(path,doc):
        if path.name != "protocol.json":
            return save(path,doc)
        for task in doc["tasks"]:
            row = selected[task["from_archive"]]
            if ("staging_total_gap_m" in task or task["correction_role"] != row["role"] or
                    task["archived_joints"] != row["joints"].tolist() or row["after_packet"] not in doc["inputs"]):
                raise ValueError("Do not perturb, relabel, or use an unsigned continuation of an actual driven state")
            task["key"] = task["key"].replace("_driven_reopen_", "_driven_open_error_")
            task |= dict(observed_after_ns=row["after_stamp"],observed_after_packet=row["after_packet"],
                         observed_distance_change_m=row["after_distance"]-row["distance"])
        doc.pop("empty_jaw_recovery")
        pins = doc["inputs"] | fingerprints([Path(__file__)])
        require_hashes(pins)
        doc |= dict(inputs=pins,driven_open_approach=SCHEMA,intervention_is_training_only=False,
                    scope="Actual open-jaw states from a driven training-only VLA failure. The original measured "
                    "joints and parked geometry are replayed by an offline collision-checked physical teacher. No autonomous "
                    "success claimed; only complete same-fruit retention and stow may enter imitation training.")
        return save(path,doc)

    with (patch.object(driven.recovery,"empty_observations",lambda *_a, **_k:[]),
          patch.object(driven,"open_pose_candidates",selection),patch.object(driven,"save",signed)):
        driven.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","fixed-plugin","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--pair",nargs=2,type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--per-tree",type=int,choices=(1,2),default=2)
    p.add_argument("--collection-only",action="store_true")
    run(p.parse_args())
