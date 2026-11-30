"""Extend the existing panorama corpus with newly witnessed original training trees."""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

from . import build_orchard_panorama as base, orchard_overview_panorama as optics
from .build_coordinate_free_orchard import group, mark_launch, partial_clips
from .continuous_joint_observation import index_frames, recorded_state
from .fit_continuous_custody_mix import audited_case
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read, save


def register(a, doc, layout):
    records, reports = [], []
    historical = a.baseline/"panorama_admission.json"
    partial = read(a.partial)
    roster_path = a.wave/"protocol.json"
    roster = read(roster_path)
    if roster["purpose"]!="additional_panorama_training_trees_only":
        raise ValueError("Only a prospectively registered original training wave is eligible")
    inventory = {r["site"]:r["tree"] for r in read(a.inventory)["rows"]}
    allowed = {r["tree"] for r in doc["rows"] if r["split"]=="train"}
    held = {r["tree"] for r in doc["rows"] if r["split"]!="train"}
    whole = {r["tree"] for r in doc["rows"] if r["scope"]==optics.SCOPE
             and r.get("physical_scope","complete") == "complete"}
    previous = set(whole)
    if len(whole)<3 or allowed&held or doc["overview_panorama"]!=optics.document():
        raise ValueError("Preserve the established tree split, physical coverage and optical calibration")
    pins = (fingerprints([Path(__file__),a.inventory,roster_path,historical,a.partial]) |
            read(historical)["inputs"] | roster["inputs"] | partial["inputs"])
    require_hashes(pins)
    partial_by_site = {site:(proof,windows) for site,_,proof,windows,_ in partial_clips(a.partial,inventory)}
    claimed_prefixes = set()
    for task in roster["tasks"]:
        site,tree = task["site"],task["tree"]
        if tree not in allowed-held-previous or inventory[site]!=tree:
            raise ValueError("Do not use a held tree or count a previous demonstration again")
        root = a.wave/"trials"/task["key"]
        status = a.wave/"results"/(root.name+".json")
        result = read(status)
        if result["case"] != task:
            raise ValueError("Use the original frozen physical capture task")
        tape = root/"continuous"/site
        if result["exit"]==0:
            proof = root/"verified_stow_to_tray.json"
            if Path(result["verified"])!=proof or site in partial_by_site:
                raise ValueError("A complete physical demo requires its own positive custody receipt")
            measured, evidence = audited_case(proof,inventory)
            certified = read(proof)["signed"]
            require_hashes(certified)
            if measured["tree"]!=tree or Path(read(proof)["episode"])!=tape:
                raise ValueError("Physical custody receipt refers to a different scene or recording")
            windows = [(w,group(w,k)) for k,v in measured["groups"].items() for w in v]
            physical = "complete"
            whole.add(tree)
            pins |= evidence | certified
        elif site in partial_by_site:
            proof, windows = partial_by_site[site]
            if result.get("verified") or (root/"verified_stow_to_tray.json").exists():
                raise ValueError("A prefix cannot replace a complete physical receipt")
            if any(label not in ("approach","close","hold","twist","retreat") for _,label in windows):
                raise ValueError("No carry, release or return supervision can come from an incomplete episode")
            certified = partial["inputs"]
            physical = "pretransfer_only"
            claimed_prefixes.add(site)
            windows = [(w,group(w,k)) for w,k in windows]
        else:
            continue
        mission = root/"scene/rdk/mission.json"
        calibration = read(mission)
        optics.require_mount(calibration["task_overview_pose"])
        angles = calibration["research_overview_yaw_offsets_rad"]
        if (abs(calibration["research_overview_hfov_rad"]-optics.WIDE_FOV)>1.e-8 or
                any(abs(angles[k if k!="center" else "wide"]-v)>1.e-8 for k,v in optics.CAMERA_YAW.items())):
            raise ValueError("The original panorama lens mount and coverage must be unchanged")
        sample_file,side_file = tape/"samples.jsonl",tape/"side_lenses.jsonl"
        main,side = index_frames(sample_file),index_frames(side_file)
        pins |= fingerprints([proof,status,mission,sample_file,side_file])
        counts = Counter()
        for w,stage in mark_launch(windows,True):
            t = w.stamp_ns
            paths = base.joined(main[t],side[t],t) if t in side else None
            if paths is None:
                continue
            if any(p.parent!=tape or str(p) not in certified for p in w.tracks):
                raise ValueError("The wrist and center images must be signed by the same physical trial")
            try:
                state = recorded_state(w)
                layout.normalize(state[8:])
            except (ValueError,KeyError):
                continue
            lenses = [tape/paths[name] for name in ("left","right")]
            pins |= fingerprints(lenses)
            row = dict(site=site,tree=tree,split="train",scope=optics.SCOPE,physical_scope=physical,
                       stage=stage,tape=str(tape),time_ns=t)
            records.append((row,state,w.actions,w.tracks,lenses))
            counts[stage] += 1
        if (not counts or not counts["close"] or
                (physical=="complete" and not all(counts[s] for s in ("carry","open","return")))):
            raise ValueError(f"Synchronized {physical} evidence is missing a scored stage at {site}: {counts}")
        reports.append(dict(site=site,tree=tree,physical_scope=physical,recording=str(tape),counts=dict(counts),proof=str(proof)))
    if len(whole-previous)<2 or claimed_prefixes!=set(partial_by_site):
        raise ValueError("Extension requires two new full demonstrations and every explicitly registered prefix")
    require_hashes(pins)
    return records,reports,pins


def run(a):
    receipt = a.output/"panorama_admission.json"
    history = read(a.baseline/receipt.name)

    def combined_save(path, data):
        if path!=receipt:
            return save(path,data)
        all_records = history["recordings"]+data["recordings"]
        scopes = Counter(r.get("physical_scope","complete") for r in all_records)
        save(path,data|dict(recordings=all_records,windows=history["windows"]+data["windows"],
            trees=len({r["tree"] for r in all_records}),added_recordings=data["recordings"],
            complete_recordings=scopes["complete"],pretransfer_recordings=scopes["pretransfer_only"],
            scope="Original panorama teacher episodes. Incomplete episodes supervise only witnessed pre-transfer actions."))
        print(json.dumps(dict(total_recordings=len(all_records),new_windows=data["windows"],scopes=scopes)),flush=True)

    with patch.object(base,"collect",register), patch.object(base,"save",combined_save):
        base.build(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline","wave","inventory","partial","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=True)
    run(p.parse_args())
