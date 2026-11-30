"""Physically record wrist-limit corrections from archived training-only VLA postures."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..native_joint_chunk import NativeChunk
from . import orchard_panorama_recovery_capture as panoramic,orchard_wide_recovery_capture as wide
from .approach_capture import fingerprints,require_hashes
from .joint_stations import read,save


def nominate(rows,first_contact,plant,axis,already):
    usable = []
    for row in rows:
        if str(row["raw"]) in already or (first_contact is not None and row["stamp"]>=first_contact-100_000_000):
            continue
        q = row["joints"][:6]
        gap = min(plant.upper[axis]-q[axis],q[axis]-plant.lower[axis])
        if .008 <= gap <= .210 and np.all(q>=plant.lower) and np.all(q<=plant.upper):
            usable.append((row,float(gap)))
    chosen = []
    for ideal in (.175,.050,.012):
        possible = [item for item in usable if all(abs(item[0]["stamp"]-prev["stamp"])>=1_000_000_000 and
                   np.max(np.abs(item[0]["joints"][:6]-prev["joints"][:6]))>.15 for prev in chosen)]
        if possible:
            nearest = min(possible,key=lambda pair:(abs(ideal-pair[1]),pair[0]["stamp"]))
            chosen.append(nearest[0])
    return sorted(chosen,key=lambda r:r["stamp"])


def run(a):
    urdf = a.source/"scene/vehicle.urdf"
    plant = NativeChunk(urdf).arm
    excluded = read(a.prior)
    require_hashes(excluded["inputs"])
    used = {r["source"] for r in excluded["cases"]}
    axis = a.joint-1
    choices = {}

    def eligible(rows,contact):
        selected = nominate(rows,contact,plant,axis,used)
        if len(selected)<2:
            raise ValueError("Too few genuinely visited, distinct pre-contact training postures near this joint limit")
        choices.update({str(r["raw"]):r["joints"][:6].tolist() for r in selected})
        return selected

    with patch.object(wide,"select_frontier",eligible):
        panoramic.run(a)
    result = a.output/"verified_four_lens_recovery.json"
    correction = read(result)
    recovered = []
    for row in correction["cases"]:
        initial,actual,goal = (np.asarray(x) for x in (choices[row["source"]],row["actual_start_joints"][:6],
                                                        row["actual_end_joints"][:6]))
        margin = lambda q:min(plant.upper[axis]-q[axis],q[axis]-plant.lower[axis])
        start,end = margin(actual),margin(goal)
        if not (0. < start <= .22 and abs(start-margin(initial))<.006 and end-start>=.05):
            raise ValueError("The physically executed correction must restore the original wrist margin")
        recovered.append(dict(recording=row["episode"],source=row["source"],start_rad=float(start),end_rad=float(end),
                              windows=row["windows"],end_tcp_error_m=row["goal_position_error_m"]))
    inputs = correction["inputs"]|excluded["inputs"]|fingerprints([result,a.prior,urdf,Path(__file__)])
    require_hashes(inputs)
    save(a.output/"verified_limit_corrections.json",dict(joint=a.joint,examples=recovered,inputs=inputs,
         scope="Physically executed training-only pre-contact correction; original orchard and current stock limits."))
    print(dict(joint=a.joint,examples=recovered),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source","reference","manifest","bench","fixed-plugin","output","prior"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--joint",type=int,choices=(4,6),default=6)
    run(p.parse_args())
