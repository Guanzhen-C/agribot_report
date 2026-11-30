"""Seed new original stops from the measured arm at actual retained stem captures."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_chunk import MAX_JOINT_AGE_NS
from ..parked_scene import MountedArm
from . import anchored_reach, full_orchard_grasp_transfer as transfer, full_orchard_ground_arm as arm
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read
from .orchard_new_station_collection import RESERVED
from .orchard_seeded_station_probe import seeded_ik


def physical_witnesses(progress, targets):
    signed = progress["inputs"].copy()
    donors, used = [], set()
    for name, row in progress["sites"].items():
        if row["tree"] in RESERVED:
            continue
        for entry in row["stationary_native"]:
            proof = Path(entry["proof"])
            if proof in used:
                raise ValueError("Duplicate actual physical pick cannot count as a new transfer template")
            used.add(proof)
            run = proof.parent
            contact, raw = run/"physical_pick.json", run/"continuous"/name/"samples.jsonl"
            harvest, plan = run/"harvest.json", run/"physical_trial_plan.json"
            pick, witness = read(contact), read(proof)
            require_hashes(witness.get("signed",witness.get("inputs",{}))|pick["evidence"])
            grip, broken = pick["grip"], pick["break_event"]
            if (name!=pick["site"] or name!=witness["site"] or len(pick["tray_positions"])!=5 or
                    not grip["sim_s"]<broken["sim_s"]<pick["opening"]["sim_s"] or not broken["left"] or not broken["right"]):
                raise ValueError("Use physically retained, intentionally released original fruit")
            t_grip = round(grip["sim_s"]*1.e9)
            best = None
            with raw.open() as stream:
                for line in stream:
                    sample = json.loads(line)
                    if not isinstance(sample.get("t_ns"),int) or not isinstance(sample.get("feedback_ns"),int):
                        continue
                    dt = abs(sample["t_ns"]-t_grip)
                    if 0<=sample["t_ns"]-sample["feedback_ns"]<=MAX_JOINT_AGE_NS and dt<=180_000_000 and (
                            best is None or dt<abs(best["t_ns"]-t_grip)):
                        best = sample
            base = pick["base_in_world"]
            point, _ = transfer.stem_point(targets[name])
            relative = Rotation.from_quat(base[3:]).inv().apply(point-base[:3])
            if best is None or not np.isfinite(best["measured"]).all() or np.linalg.norm(np.asarray(best["measured"][:3])-relative)>.026:
                continue
            chosen = next((e["angle"] for e in read(harvest)["events"] if e["event"]=="grasp_rehearsed_with_loaded_path"),
                          read(plan)["angle"])
            donors.append(dict(site=name,tree=row["tree"],local=best["measured"][:3],height=float(point[2]),angle=chosen,
                receipt=str(proof),actual_contact_frame_ns=best["t_ns"],source_joint_pose=best["measured_joints"]))
            signed |= fingerprints([proof,raw,contact,harvest,plan])
    return donors,signed


def propose(args):
    doc = read(args.progress)
    required = set(doc["sites"])
    require_hashes(doc["inputs"])
    args.exclude = list(set(args.exclude) | {name for name,row in doc["sites"].items()
        if row["stationary_native"] or row["whole_route_demonstrations"] or row["tree"] in RESERVED})
    initial_read = transfer.read
    focus = read(args.focus) if args.focus else None
    cohort = {r["site"] for r in focus["candidates"]} if focus else required
    if not cohort<=required:
        raise ValueError("Target selection includes a different fruit inventory")

    def read_current(path):
        data = initial_read(path)
        if path == args.coverage:
            if {r["site"] for r in data["rows"]} != required:
                raise ValueError("Do not change original fruit identity in the new stop search")
            data |= dict(inputs=data["inputs"]|fingerprints([args.progress,Path(__file__),*([args.focus] if focus else [])]),
                rows=[r for r in data["rows"] if r["site"] in cohort])
        return data

    with (patch.object(transfer,"read",read_current),
          patch.object(transfer,"witnesses",lambda _, targets:physical_witnesses(doc,targets))):
        transfer.run(args)


def check(args):
    original, emit = anchored_reach.planning_session, arm.save
    source = Path(read(args.catalogue)["source"])
    plant = MountedArm(ET.parse(source/"vehicle.urdf").getroot())

    @contextmanager
    def seeded(*a):
        with original(*a) as oracle:
            with patch.object(oracle,"ik",lambda xyz,rot,start:seeded_ik(oracle,plant,xyz,rot,start)):
                yield oracle

    def sealed(path,doc):
        if path.name in ("registration.json","arm_preflight.json"):
            doc |= dict(inputs=doc["inputs"]|fingerprints([Path(__file__),Path(seeded_ik.__code__.co_filename)]))
        return emit(path,doc)

    with patch.object(anchored_reach,"planning_session",seeded), patch.object(arm,"save",sealed):
        arm.run(args)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("propose","check"))
    path=lambda s:Path(s).resolve()
    for name in ("campaign","snapshot","terrain","catalogue","frontier","coverage","progress","focus","output","proposal"):
        p.add_argument("--"+name,type=path,required=name in ("catalogue","output"))
    p.add_argument("--avoid",type=path,action="append",default=[])
    p.add_argument("--exclude",action="append",default=[])
    p.add_argument("--site",action="append",default=[])
    p.add_argument("--limit",type=int,default=24)
    p.add_argument("--parks",type=int,default=2)
    p.add_argument("--tries",type=int,default=24)
    p.add_argument("--width",type=int,default=14)
    p.add_argument("--angles",type=int,default=6)
    a=p.parse_args()
    if a.command=="propose":
        if not all((a.campaign,a.snapshot,a.terrain,a.frontier,a.coverage,a.progress)):
            p.error("The motion evidence and calibrated terrain are required for proposals")
        propose(a)
    else:
        if a.proposal is None:
            p.error("Check a frozen original-scene proposal")
        check(a)
