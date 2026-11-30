"""Admit only signed, physically executed corrections with the full four-source RGB packet."""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

from . import build_orchard_panorama as base,orchard_overview_panorama as optics
from .build_orchard_correction_corpus import clips
from .continuous_joint_observation import index_frames,recorded_state
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read,save


def collect(a,doc,layout):
    history = a.baseline/"panorama_admission.json"
    inventory = {r["site"]:r["tree"] for r in read(a.inventory)["rows"]}
    train = {r["tree"] for r in doc["rows"] if r["split"]=="train"}
    held = {r["tree"] for r in doc["rows"] if r["split"]!="train"}
    registry = dict(held_trees=sorted({r["tree"] for r in doc["rows"] if r["split"]=="test"}),
                    route_validation_trees=sorted({r["tree"] for r in doc["rows"] if r["split"]=="validation"}))
    if train&held or doc["overview_panorama"]!=optics.document():
        raise ValueError("Original held trees, optics and image convention must not change")
    records,reports,past = [],[],set()
    pins = read(history)["inputs"]|fingerprints([history,a.baseline/"manifest.json",a.inventory,Path(__file__)])
    for admitted in a.recovery:
        folder = admitted.parent
        receipt = read(admitted)
        basic = folder/"recorded_recoveries.json"
        if ([r for r in read(basic)["cases"] if r["status"]=="captured"]!=receipt["cases"] or
                any(Path(r["source"]).parent!=Path(receipt["source"]) for r in receipt["cases"])):
            raise ValueError("Require the original measured correction and independent four-lens receipt")
        require_hashes(receipt["inputs"])
        episodes,_,raw = clips(basic,inventory,registry)
        pins |= raw|receipt["inputs"]|fingerprints([admitted,basic])
        mission = folder/"scene/rdk/mission.json"
        calibration = read(mission)
        optics.require_mount(calibration["task_overview_pose"])
        angles = calibration["research_overview_yaw_offsets_rad"]
        if (abs(calibration["research_overview_hfov_rad"]-optics.WIDE_FOV)>1.e-8 or
                any(abs(angles[k if k!="center" else "wide"]-v)>1.e-8 for k,v in optics.CAMERA_YAW.items())):
            raise ValueError("Do not compare recovery data from a different image projection")
        cases = {r["episode"]:r for r in receipt["cases"]}
        for site,tree,_proof,windows,scope in episodes:
            if tree not in train-held or tree!=inventory[site] or scope!="correction_only":
                raise ValueError("Only original training-tree correction tapes are eligible")
            tape = windows[0][0].tracks[0].parent
            physical = cases[tape.name]
            if tape in past or tape.parent!=folder/"continuous":
                raise ValueError("Duplicate or substituted recovery tape")
            past.add(tape)
            samples,sidecar = tape/"samples.jsonl",tape/"side_lenses.jsonl"
            main,sides = index_frames(samples),index_frames(sidecar)
            counts = Counter()
            for window,stage in windows:
                if stage not in ("correction_onset","correction_motion"):
                    raise ValueError("Staging, unverified fruit handling and release cannot supervise corrections")
                tick = window.stamp_ns
                side = base.joined(main[tick],sides[tick],tick) if tick in sides else None
                if side is None:
                    continue
                if any(p.parent!=tape or str(p.resolve()) not in receipt["inputs"] for p in window.tracks):
                    raise ValueError("Correction RGB is not signed by this original capture")
                try:
                    state = recorded_state(window)
                    layout.normalize(state[8:])
                except (ValueError,KeyError):
                    continue
                lr = [tape/side[direction] for direction in ("left","right")]
                records.append((dict(site=site,tree=tree,split="train",scope=optics.SCOPE,
                                     stage=stage,tape=str(tape),time_ns=tick),state,window.actions,window.tracks,lr))
                pins |= fingerprints(lr)
                counts[stage] += 1
            if counts:
                reports.append(dict(site=site,tree=tree,physical_scope="correction_only",proof=str(admitted),
                                    recording=str(tape),source=str(physical["source"]),counts=dict(counts)))
            pins |= fingerprints([samples,sidecar,mission])
    if len(records)<180 or len(reports)<3 or len({r["tree"] for r in reports})<2:
        raise ValueError("Need at least 180 synchronized training windows, three corrections and two original trees")
    require_hashes(pins)
    return records,reports,pins


def run(a):
    admission = a.output/"panorama_admission.json"
    old = read(a.baseline/admission.name)

    def verified(path,doc):
        if path!=admission:
            return save(path,doc)
        additions = doc["recordings"]
        records = old["recordings"]+additions
        save(path,doc|dict(recordings=records,windows=old["windows"]+doc["windows"],
             trees=len({r["tree"] for r in records}),added_recordings=old["added_recordings"]+additions,
             pose_shift_recordings=old["pose_shift_recordings"],correction_recordings=additions,
             scope="Continuous correction-only phases are measured to pre-grasp, not complete harvests."))
        print(json.dumps(dict(new_correction_windows=doc["windows"],summaries=additions)),flush=True)

    with patch.object(base,"collect",collect),patch.object(base,"save",verified):
        base.build(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path=lambda value:Path(value).resolve()
    for name in ("baseline","inventory","output"):
        p.add_argument("--"+name,type=path,required=True)
    p.add_argument("--recovery",type=path,action="append",required=True)
    run(p.parse_args())
