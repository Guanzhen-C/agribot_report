"""Shorten independently observed, map-screened shifts for new whole-task teachers."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import collect_shifted_panorama_training as shifts
from .approach_capture import fingerprints,require_hashes
from .capture_diverse_panorama_parks import SCHEMA as PARKS
from .joint_stations import read,save


SCHEMA = "same-fruit-new-training-tree-tight-shift-v1"


def shortened(nominal, task, scale):
    old = shifts.batch.offset(nominal,task["offset"])
    if not np.allclose(old,task["park"],rtol=0.,atol=1.e-6) or not 0.<scale<1.:
        raise ValueError("The proposed stop must lie on the original checked chassis sweep")
    delta = [float(x*scale) for x in task["offset"]]
    expected = shifts.batch.offset(nominal,delta)
    if not .055<=math.hypot(*delta[:2])<=.095 or abs(delta[2])<.045:
        raise ValueError("The new teaching park must still provide a substantially different real viewing ray")
    return expected,delta


def register(a):
    parked,visual,whole,manifest,prior = map(read,(a.parks,a.optical,a.admission,a.manifest,a.previous))
    if (parked["schema"]!=PARKS or visual["schema"]!="registered-real-panorama-station-parallax-v1" or
            prior["purpose"]!=shifts.PURPOSE or parked["manifest"]!=str(a.manifest)):
        raise ValueError("Use only the real original orchard optical survey and original teacher plant")
    blocked = set(parked["excluded"]) | {r["tree"] for r in manifest["rows"] if r["split"]!="train"}
    novel = set(a.tree)
    if blocked&novel or not set(a.tree).isdisjoint(r["tree"] for r in whole["pose_shift_recordings"]):
        raise ValueError("Chosen trees must be entirely training-only and new to measured shifted actions")
    already = {r["tree"]:r for r in whole["recordings"] if r["tree"] in novel and
               not r.get("measured_xy_shift_m") and Path(r["proof"]).name=="verified_stow_to_tray.json"}
    if set(already)!=novel or len(novel)<2:
        raise ValueError("A new difference needs at least two different trees with complete native nominal data")
    pins = fingerprints([a.parks,a.optical,a.admission,a.manifest,a.previous,Path(__file__)])
    for bank in (parked["inputs"],visual["inputs"],whole["inputs"],prior["inputs"]):
        if any(pins[p]!=bank[p] for p in pins.keys()&bank.keys()):
            raise ValueError("The old and new independently certified original orchard sources disagree")
        pins |= bank
    require_hashes(pins)
    registered = {r["key"]:r for r in parked["tasks"]}
    candidates = {tree:[] for tree in novel}
    for observation in visual["rows"]:
        if observation["tree"] not in candidates or observation["status"]!="target_supported":
            continue
        file = Path(observation["receipt"])
        captured = read(file)
        if captured["key"] not in registered:
            continue
        planned = registered[captured["key"]]
        nominal = read(Path(already[planned["tree"]]["proof"]))
        if nominal["site"]!=captured["site"] or planned["reference"]!=nominal["reference"]:
            raise ValueError("The different view must concern the same independently witnessed physical fruit")
        if str(file) not in pins or not np.allclose(captured["requested"],planned["park"],rtol=0.,atol=1.e-6):
            raise ValueError("Use signed actual optical support from this map-screened pose")
        norm = math.hypot(*planned["offset"][:2])
        scale = min(.78,.080/norm)
        park,delta = shortened(nominal["park"],planned,scale)
        row = {k:planned[k] for k in ("site","tree","reference")}
        row.update(park=park, offset=delta, optical_donor=str(file), optical_fraction=scale)
        candidates[planned["tree"]].append((abs(delta[2]),captured["key"],row))
    tasks = []
    for tree in sorted(novel):
        group = sorted(candidates[tree])
        if not group:
            raise ValueError(f"No independently supported different view on training tree {tree}")
        best = group[0]
        # Use distinct directions where possible, without using held images or runtime labels.
        next_case = max(group[1:],key=lambda g:np.linalg.norm(np.asarray(g[2]["offset"])-best[2]["offset"]),default=None)
        for _,_,row in (best,) if next_case is None else (best,next_case):
            tasks.append(row|dict(key=f"{len(tasks)+1:03d}_{row['site']}_visible_motion_pair"))
    a.output.mkdir(parents=True,exist_ok=False)
    save(a.output/"protocol.json",prior|dict(tasks=tasks, inputs=pins, excluded=sorted(blocked),
        motion_pair_teacher=SCHEMA, scope="Training-only shorter portion of the verified original map sweep. "
        "The donor sight line is observed at its original station, not asserted at the shorter pose. "
        "New teacher actions require unchanged native motion checks, stem contacts, and tray/stow proof."))
    print(json.dumps(dict(trials=len(tasks),trees=sorted(novel),offsets=[r["offset"] for r in tasks])),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("parks","optical","admission","manifest","previous","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--tree",type=int,action="append",required=True)
    register(p.parse_args())
