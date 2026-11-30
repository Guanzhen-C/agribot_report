"""Admit only measured, completed pose-shifted pickups into the original panorama corpus."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from unittest.mock import patch

from scipy.spatial.transform import Rotation

from . import build_orchard_panorama as base, orchard_overview_panorama as optics
from .build_coordinate_free_orchard import group, mark_launch
from .continuous_joint_observation import index_frames, recorded_state
from .fit_continuous_custody_mix import audited_case
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


PURPOSES = {"shifted_original_panorama_training_only_v1","shifted_original_panorama_terminal_recorder_retry_v1"}


def yaw(q):
    return float(Rotation.from_quat(q[3:]).as_euler("xyz")[2])


def recorded_shift(reference,physical,task):
    original,actual = reference["actual_base_in_world"],physical["base_in_world"]
    distance = math.dist(actual[:2],original[:2])
    heading = abs(math.remainder(yaw(actual)-yaw(original),math.tau))
    if (distance<.05 or heading<.035 or math.dist(actual[:2],task["park"][:2])>.06
            or abs(math.remainder(yaw(actual)-task["park"][2],math.tau))>.10):
        raise ValueError("The measured park must be in the registered displaced stop, not its nominal pose")
    return distance,heading


def collect(a,doc,layout):
    old = a.baseline/"panorama_admission.json"
    inventory = {r["site"]:r["tree"] for r in read(a.inventory)["rows"]}
    trained = {r["tree"] for r in doc["rows"] if r["split"]=="train"}
    held = {r["tree"] for r in doc["rows"] if r["split"]!="train"}
    if trained&held or doc["overview_panorama"]!=optics.document():
        raise ValueError("Keep the original disjoint tree split and exact panorama")
    records,reports,cells = [],[],set()
    pins = read(old)["inputs"]|fingerprints([a.baseline/"manifest.json",old,a.inventory,Path(__file__)])
    for folder in a.wave:
        registration = folder/"protocol.json"
        wave = read(registration)
        if wave["purpose"] not in PURPOSES or not (folder/"summary.json").is_file():
            raise ValueError("Use the terminal signed camera-and-actor variation campaign")
        pins |= wave["inputs"]|fingerprints([registration,folder/"summary.json"])
        for task in wave["tasks"]:
            site,tree = task["site"],task["tree"]
            receipt_file = folder/"results"/(task["key"]+".json")
            received = read(receipt_file)
            if received["exit"] or not received["verified"]:
                continue
            identity = site,tuple(task["offset"])
            if received["case"]!=task or tree not in trained-held or tree!=inventory[site] or identity in cells:
                raise ValueError("Do not import evaluation trees or duplicate measured pose variants")
            cells.add(identity)
            root = folder/"trials"/task["key"]
            proof = root/"verified_stow_to_tray.json"
            physical_file = root/"physical_pick.json"
            case,physical = read(proof),read(physical_file)
            if (Path(received["verified"])!=proof or case["complete_route"]
                    or any(case[k]!=task[k] for k in ("site","tree","park","offset","reference"))):
                raise ValueError("Use the matching complete stow-to-tray proof from this displaced capture")
            require_hashes(case["signed"]|physical["inputs"]|physical["evidence"])
            reference = Path(task["reference"])
            shift,heading = recorded_shift(read(reference),physical,task)
            tape = root/"continuous"/site
            if Path(case["episode"])!=tape:
                raise ValueError("The original four camera streams must come from this pose trial")
            measured,evidence = audited_case(proof,inventory)
            windows = [(w,group(w,k)) for k,v in measured["groups"].items() for w in v]
            mission = root/"scene/rdk/mission.json"
            optics_cfg = read(mission)
            optics.require_mount(optics_cfg["task_overview_pose"])
            angles = optics_cfg["research_overview_yaw_offsets_rad"]
            if (abs(optics_cfg["research_overview_hfov_rad"]-optics.WIDE_FOV)>1.e-8 or
                    any(abs(angles[k if k!="center" else "wide"]-v)>1.e-8 for k,v in optics.CAMERA_YAW.items())):
                raise ValueError("Same original physically calibrated sensor geometry is required")
            s0,s1 = tape/"samples.jsonl",tape/"side_lenses.jsonl"
            raw,sides = index_frames(s0),index_frames(s1)
            counts = Counter()
            for w,stage in mark_launch(windows,True):
                t = w.stamp_ns
                images = base.joined(raw[t],sides[t],t) if t in sides else None
                if images is None:
                    continue
                if any(p.parent!=tape or str(p) not in case["signed"] for p in w.tracks):
                    raise ValueError("Refuse unsigned/reused optical data")
                try:
                    state = recorded_state(w)
                    layout.normalize(state[8:])
                except (ValueError,KeyError):
                    continue
                lr = [tape/images[direction] for direction in ("left","right")]
                records.append((dict(site=site,tree=tree,split="train",scope=optics.SCOPE,physical_scope="complete",
                                     stage=stage,tape=str(tape),time_ns=t),state,w.actions,w.tracks,lr))
                pins |= fingerprints(lr)
                counts[stage] += 1
            if not all(counts[k] for k in ("close","carry","open","return")):
                raise ValueError(f"Displaced full demonstration has unlabeled stages: {counts}")
            pins |= case["signed"]|evidence|fingerprints([proof,physical_file,reference,receipt_file,mission,s0,s1])
            reports.append(dict(site=site,tree=tree,physical_scope="complete",recording=str(tape),proof=str(proof),
                                counts=dict(counts),measured_xy_shift_m=shift,measured_yaw_shift_rad=heading))
    if len({r["tree"] for r in reports})<2 or len(records)<400:
        raise ValueError("Need two distinct complete displaced tree recordings before adaptation")
    require_hashes(pins)
    return records,reports,pins


def run(a):
    admission = a.output/"panorama_admission.json"
    history = read(a.baseline/admission.name)

    def preserved(path,doc):
        if path!=admission:
            return save(path,doc)
        added = doc["recordings"]
        records = history["recordings"]+added
        save(path,doc|dict(recordings=records,windows=history["windows"]+doc["windows"],
             trees=len({r["tree"] for r in records}),added_recordings=history["added_recordings"]+added,
             pose_shift_recordings=added,scope="Training-only signed and physically complete shifted scenes. "
                  "Measurable poses are provenance only, never part of the learner observation."))
        print(json.dumps(dict(new_shifted_windows=doc["windows"],trees=[r["site"] for r in added])),flush=True)

    with patch.object(base,"collect",collect),patch.object(base,"save",preserved):
        base.build(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda x:Path(x).resolve()
    for name in ("baseline","inventory","output"):
        p.add_argument("--"+name,type=path,required=True)
    p.add_argument("--wave",type=path,action="append",required=True)
    run(p.parse_args())
