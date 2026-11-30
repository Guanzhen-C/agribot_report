"""Admit original stowed teacher trials for four-camera left/right launch coverage."""

import argparse
import json
from pathlib import Path

import numpy as np

from ..continuous_chunk import EXECUTE_STEPS, MAX_JOINT_AGE_NS, PERIOD_NS
from ..continuous_dataset import age_allowed
from ..continuous_joint_observation import index_frames
from ..parked_scene import STOW
from .approach_capture import fingerprints, require_hashes
from .assemble_orthogonal_teacher_cohort import cohort
from .collect_wrist_view_reacquisition import contact_point, panorama_pixel
from .joint_stations import read, save


SCHEMA = "original-stowed-counterdirection-four-camera-cohort-v1"


def negative_launch(source):
    proof = read(source)
    trial = source.parent
    pick = trial/"physical_pick.json"
    tape = Path(proof["episode"])/"samples.jsonl"
    pins = proof["signed"]|fingerprints([source,pick,tape,Path(__file__)])
    require_hashes(pins)
    physical = read(pick)
    grip = round(physical["grip"]["sim_s"]*1.e9)
    frames = index_frames(tape)
    goal = contact_point(grip,frames)
    u,v = panorama_pixel(goal)
    if (not 175.<=u<=245. or not 50.<=v<=200. or proof["site"]!=physical["site"] or
            physical["grip"]["fruit"]!=physical["break_event"]["fruit"] or
            not all(physical["break_event"][k] for k in ("left","right"))):
        raise ValueError("Require a measured original pick on the other side of the installed panorama")
    witnesses = []
    for s,row in sorted(frames.items()):
        end = s+EXECUTE_STEPS*PERIOD_NS
        if not end<grip or end not in frames or max(abs(np.asarray(row["measured_joints"][:6])-STOW[:6]))>=.15:
            continue
        after = frames[end]
        if (min(row["measured"][7],after["measured"][7])<.015 or
                not all(age_allowed(r,"feedback_ns",MAX_JOINT_AGE_NS) for r in (row,after))):
            continue
        dy = after["measured"][1]-row["measured"][1]
        if dy<-.002:
            witnesses.append(dict(stamp_ns=s,after_ns=end,measured_lateral_m=float(dy)))
    if len(witnesses)<4:
        raise ValueError("The original stowed launch did not physically move in the missing direction")
    return dict(archive=str(source),same_fruit_projected_uv=[float(u),float(v)],actual_prefixes=witnesses),pins


def run(a):
    sources = [(Path(parent).resolve(),key) for parent,key in a.from_trial]
    proof = [negative_launch(root/"trials"/key/"verified_stow_to_tray.json") for root,key in sources]
    cohort(a.assembly,sources,a.manifest)
    manifest = a.assembly/"protocol.json"
    config = read(manifest)
    if config.get("fixture") is None:
        raise ValueError("Use the original collision-checked physical parking constraint")
    pins = config["inputs"]|fingerprints([manifest,Path(__file__)])
    for _,extra in proof:
        if any(pins[k]!=extra[k] for k in extra.keys()&pins.keys()):
            raise ValueError("The archives disagree on original teacher evidence")
        pins |= extra
    witnesses = [r for r,_ in proof]
    require_hashes(pins)
    a.root.mkdir(parents=True,exist_ok=False)
    save(a.root/"protocol.json",config|dict(inputs=pins,stowed_visual_direction=SCHEMA,witnesses=witnesses,
           scope="Training-only original orchard, archived opposite-direction action; new synchronized camera evidence is not assumed."))
    print(json.dumps([(t["site"],t["tree"],len(r["actual_prefixes"]))
                      for t,r in zip(config["tasks"],witnesses,strict=True)]),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("manifest","root","assembly"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--from-trial",action="append",nargs=2,required=True)
    run(p.parse_args())
