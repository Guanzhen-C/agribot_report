"""Enroll training-only corrective starts actually visited by the current native VLA."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_chunk import MAX_JOINT_AGE_NS
from ..continuous_dataset import age_allowed, sha256
from ..continuous_joint_observation import index_frames
from ..native_joint_chunk import NativeChunk
from . import collect_visited_full_harvest as worker
from . import register_native_visited_harvest as native
from .approach_capture import fingerprints, require_hashes
from .audit_orchard_approach_progress import registered_point
from .joint_stations import read, save


def external_contact(rows):
    for row in rows:
        for a, b, _ in row["contacts"]:
            for arm, other in ((a,b), (b,a)):
                if ("::manipulator_" in arm and
                        (other.startswith("orchard_geometry::") or other.startswith("harvest_apple_"))):
                    return round(row["sim_s"]*1.e9)
    return None


def variants(rows, contact, plant, point, attitude, limit):
    pools = {"realign_near": [], "reacquire": []}
    pinch = attitude.apply([0.,1.,0.])
    for row in rows:
        if contact is not None and row["stamp"] >= contact-150_000_000:
            continue
        joints, tcp = row["joints"], row["tcp"]
        q = joints[:6]
        if (np.any(q < plant.lower+.024) or np.any(q > plant.upper-.024) or
                np.max(np.abs(q-worker.stock.STOW[:6])) < .24 or np.min(joints[-2:]) < .004 or
                abs(joints[-1]-joints[-2]) > .002):
            continue
        distance, heading, inside = worker.bearing(tcp, point)
        jaw = Rotation.from_quat(tcp[3:7]).apply([0.,1.,0.])
        angle = np.degrees(np.arccos(np.clip(abs(jaw@pinch),0.,1.)))
        evidence = row | dict(distance=float(distance), heading=float(heading),
                              jaw_axis_error_deg=float(angle), inside_frustum=bool(inside))
        if .070 <= distance <= .250 and angle >= 32.:
            pools["realign_near"].append((abs(distance-.14)+.0004*abs(angle-60.), evidence))
        if .115 <= distance <= .650 and not inside and heading < .92:
            pools["reacquire"].append((abs(distance-.26)+.10*(heading+1.), evidence))
    results = []
    for role in pools:
        for _cost,row in sorted(pools[role],key=lambda t:(t[0],t[1]["stamp"])):
            if all(abs(row["stamp"]-s["stamp"]) >= 720_000_000 and
                   np.max(np.abs(row["joints"][:6]-s["joints"][:6])) >= .18 for s in results):
                results.append(row | dict(role=role))
                break
        if len(results) == limit:
            break
    return results


def enroll(run, teacher, manifest, fixed, limit):
    path = teacher/"protocol.json"
    original, live = read(path), read(run/"protocol.json")
    site = live["site"]
    matched = [r for r in original["tasks"] if r["site"] == site and
               np.allclose(r["park"],live["park"],atol=1.e-6,rtol=0)]
    if len(matched)!=1 or original["schema"] != worker.stock.SCHEMA:
        raise ValueError("The original teacher and current VLA did not use the same qualified parking goal")
    case, = matched
    folder = teacher/"trials"/case["key"]
    receipt, observed = folder/"verified_stow_to_tray.json", folder/"physical_pick.json"
    proof, physical = read(receipt), read(observed)
    if (proof["site"],proof["tree"],proof["schema"]) != (site,case["tree"],worker.stock.SCHEMA) or len(proof["tray_witnesses"]) < 5:
        raise ValueError("Require actual same-fruit grasp, deposit and final stow proof")
    tape = Path(proof["episode"])/"samples.jsonl"
    time = round(physical["grip"]["sim_s"]*1.e9)
    near = max((r for t,r in index_frames(tape).items()
                if 0 <= time-t <= 125_000_000 and age_allowed(r,"feedback_ns",MAX_JOINT_AGE_NS)),
               key=lambda r:r["feedback_ns"])
    paper, actual = physical["base_in_world"],run/"audit_actual_base_pose.json"
    parked = read(actual)["base_in_world"]
    change = Rotation.from_quat(parked[3:]).inv()*Rotation.from_quat(paper[3:])
    if np.linalg.norm(np.asarray(paper[:3])-parked[:3]) > .18 or change.magnitude() > .18:
        raise ValueError("The archived grasp uses a different measured approach posture")
    point = registered_point(near["measured"][:3],paper,parked)
    attitude = change*Rotation.from_quat(near["measured"][3:7])
    urdf, expected = run/"scene/vehicle.urdf", folder/"scene/vehicle.urdf"
    if sha256(urdf)!=sha256(expected):
        raise ValueError("Different mount or actuator limits cannot certify a recovery")
    plant = NativeChunk(urdf).arm
    if str(fixed) not in live["inputs"] or original.get("fixture",str(fixed)) != str(fixed):
        raise ValueError("Keep the original privately parked configuration")
    spec = worker.physical.witnessed_reference(Path(case["reference"]),Path(original["bench"]))
    with (patch.object(worker.source,"contact_time",external_contact),
          patch.object(worker.source,"select_frontier",lambda frames, contact:variants(frames,contact,plant,point,attitude,limit))):
        selected, new = native.checked(run,spec,manifest)
    pins = new | proof["signed"] | original["inputs"] | fingerprints([path,receipt,observed,tape,actual,expected])
    tasks = [case | dict(key=f"{site}_visited_{i+1:02d}", from_archive=str(r["raw"]),
        archived_joints=r["joints"].tolist(), archived_ns=r["stamp"], screening_distance_m=r["distance"],
        screening_heading=r["heading"], initial_error_deg=r["jaw_axis_error_deg"], correction_role=r["role"],
        geometric_frustum_record=r["inside_frustum"]) for i,r in enumerate(selected)]
    return original, tasks, pins


def run(a):
    pins = fingerprints([a.manifest,a.fixed_plugin,Path(__file__)])
    common, tasks, skipped = None, [], []
    for path, teacher in a.pair:
        root, bench = Path(path).resolve(), Path(teacher).resolve()
        try:
            original, found, signed = enroll(root,bench,a.manifest,a.fixed_plugin,a.per_tree)
        except (ValueError,FileNotFoundError) as error:
            skipped.append(dict(run=str(root),reason=str(error)))
            continue
        layout = {k:original[k] for k in ("schema","source","bench")}
        if common is not None and layout != common:
            raise ValueError("Different original orchard or mechanical contact setup")
        if any(signed[k]!=pins[k] for k in signed.keys() & pins.keys()):
            raise ValueError("Conflicting source hashes at a shared original asset")
        common = layout
        pins |= signed
        tasks.extend(found)
    trees = {t["tree"] for t in tasks}
    needed = 1 if a.collection_only else 2
    if len(trees) < needed:
        raise ValueError(f"Need current-policy recovery starts on at least {needed} training trees: {skipped}")
    require_hashes(pins)
    a.output.mkdir(parents=True,exist_ok=False)
    save(a.output/"protocol.json",common | dict(inputs=pins, fixture=str(a.fixed_plugin), tasks=tasks,
        full_visited_schema=worker.SCHEMA, excluded=skipped, collection_only=a.collection_only,
        scope="Physically visited open-jaw starts for offline teacher recording only; no model action is replaced."))
    print(json.dumps(dict(tasks=[(r["key"],r["correction_role"]) for r in tasks], excluded=skipped)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("output","manifest","fixed-plugin"):
        p.add_argument("--"+key, type=lambda x:Path(x).resolve(),required=True)
    p.add_argument("--pair", nargs=2, action="append", required=True, metavar=("VLA_ARCHIVE","TEACHER_BATCH"))
    p.add_argument("--per-tree", type=int, choices=(1,2), default=2)
    p.add_argument("--collection-only", action="store_true",
                   help="Permit an individual offline teacher recording, never a training admission")
    run(p.parse_args())
