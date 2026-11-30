"""Record verified before/after advance pairs on the published orchard's other fruit."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import native_orchard_assay_transfer as drive, native_orchard_identity_transfer as identity
from . import native_orchard_transfer as native, native_orchard_views as views
from .approach_capture import fingerprints, require_hashes
from .collect import simulation_slot
from .joint_stations import read, save


SCHEMA = "original-orchard-verified-advance-pairs-v162"
FRUITS = ("harvest_apple_5","harvest_apple_7")
ROSTER = (
    ("train","p36",0),("train","p34",1),("train","p38",0),
    ("train","p38",1),("train","p41",0),("train","p42",1),
    ("park_validation","p33",0),("park_validation","p37",1),
)


def freeze(survey, out):
    view_path, spec_path = survey/"verified_view_survey.json", survey/"protocol.json"
    screen,spec = read(view_path),read(spec_path)
    if screen["schema"] != views.SCHEMA:
        raise ValueError("Use the installed orchard with its original surveyed camera")
    rows = {r["id"]:r for r in screen["rows"] if r["state"] == "captured"}
    jobs = []
    for split,park_id,fruit in ROSTER:
        park = rows[park_id]
        chosen, other = FRUITS[fruit], FRUITS[1-fruit]
        side = views.paired_order(park["conditions"][0]["support"],chosen,other)
        if side is None:
            raise ValueError(f"Registered training pair lacks original nominal visibility: {park_id}")
        case = dict(park=park["park"],id=park_id,target=chosen,context=other,side=side)
        jobs.append(dict(id=park_id+"_apple"+chosen[-1],split=split,case=case))
    partitions = {s:{r["case"]["id"] for r in jobs if r["split"]==s} for s in ("train","park_validation")}
    if partitions["train"] & partitions["park_validation"] or {r["case"]["target"] for r in jobs} != set(FRUITS):
        raise ValueError("Use independent poses and exclude all apple-6 targets")
    package = Path(__file__).resolve().parents[1]
    root = Path(spec["source"])
    inputs = screen["inputs"] | fingerprints([view_path,spec_path,Path(__file__),
               package/"full_local.py",package/"task_vla_rollout.py",package/"task_vla_wire.py",
               native.REPO/"ros2_ws/src/agribot_hil_apple/agribot_hil_apple/harvest.py",root/"rdk/mission.json"])
    require_hashes(inputs)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"protocol.json",dict(schema=SCHEMA,source=spec["source"],adapter=spec["adapter"],inputs=inputs,jobs=jobs,
         scope="Original fruit 5 and 7 only, preserved trees, scenery, camera, collision and contact guards. "
               "No target-6 images from V160/V161 are used. Validation is by park; target identities overlap."))


def verify_stroke(pre, final):
    if (pre["phase"] != "pregrasp" or final["phase"] != "at_stem" or pre["model"] != final["model"] or
            final["step"] != pre["step"]+1 or any(final[k] <= pre[k] for k in ("wrist_stamp_ns","overview_stamp_ns"))):
        raise ValueError("Use temporally paired before/after measurements around one legal advance")
    gap = drive.recorded_pose_gap(pre["base"],final["base"])
    d = np.subtract(final["tcp"],pre["tcp"])
    traveled = float(np.dot(d,pre["axis"]))
    lateral = float(np.linalg.norm(d-traveled*np.asarray(pre["axis"])))
    if (gap["position_m"]>.005 or gap["angle_rad"]>.015 or not .065 <= traveled <= .085 or lateral>.003 or
            not .065 <= pre["remaining_m"] <= .085 or final["remaining_m"] > .003):
        raise ValueError("The open-jaw advance was not independently measured at the same stationary base")
    return dict(travel_m=traveled,lateral_m=lateral,base_gap=gap)


def record(source, directory, job):
    import full_local as engine
    from parked_scene import VIEW_DISTANCE
    from task_vla_rollout import WholePick

    case = job["case"]
    mission,_ = native.source_manifest(source)
    if case["target"] not in FRUITS:
        raise ValueError("Diagnostic apple 6 may not enter this data bank")
    private = directory/"input"
    (private/"rdk").mkdir(exist_ok=False,parents=True)
    for name in identity.FILES:
        (private/name).symlink_to(source/name)
    save(private/"rdk/mission.json",identity.with_pickup(mission,case))
    actual = directory/"parked"
    load, sense, dispatch = engine.prepare, WholePick.observe, WholePick.execute

    def prepare(src,scene,*args,**kwargs):
        manifest = load(src,scene,*args,**kwargs)
        native.check_clone(src,scene)
        return manifest

    def measured(pick, step, *args, **kwargs):
        result = sense(pick,step,*args,**kwargs)
        if pick.phase in ("pregrasp","at_stem"):
            _,raw,wrist,overview,obs,_ = result
            base = obs["base_in_world"]
            tcp = raw[2:5]*.5
            if math.dist(base[:2],case["park"][:2])>.06 or pick.model != case["target"]:
                raise RuntimeError("Advance data are not from the registered target and park")
            pick.arm.event("native_advance_pair_frame",model=pick.model,phase=pick.phase,step=step,base=base,
                           wrist_stamp_ns=wrist,overview_stamp_ns=overview,tcp=tcp.tolist(),axis=pick.direction.tolist(),
                           remaining_m=math.dist(tcp,pick.target+VIEW_DISTANCE*pick.direction))
        return result

    def execute(pick,action):
        if action.name.startswith("SELECT_"):
            identity.confirm_selection(case,pick.choices,action.name)
        return dispatch(pick,action)

    argv = [engine.__file__,"--source",str(private),"--output",str(actual),"--arm-only","--record-vla-task",
            "--park-pose",*map(str,case["park"]),"--task-side",case["side"],"--test-offset-mm","0"]
    error = None
    with (patch.dict(os.environ,{}),patch.object(sys,"argv",argv),patch.object(engine,"prepare",prepare),
          patch.object(WholePick,"observe",measured),patch.object(WholePick,"execute",execute)):
        try:
            engine.main()
        except (RuntimeError,ValueError,TimeoutError) as veto:
            error = str(veto)
    path = actual/"harvest.json"
    demo = actual/"whole_task/demonstration.npz"
    old = read(path) if path.is_file() else None
    shots = [e for e in old["events"] if e["event"]=="native_advance_pair_frame"] if old else []
    checked = None
    if not error:
        try:
            pre,post = shots
            checked = verify_stroke(pre,post)
            grasp = native.event(old["events"],"stem_contacts_confirmed",model=case["target"])
            drop = native.event(old["events"],"fruit_deposited",model=case["target"])
            finish = native.event(old["events"],"vla_task_completed",model=case["target"],scripted_demonstration=True)
            native.event(old["events"],"task_action_executed",action="ADVANCE",step=pre["step"],model=case["target"])
            native.event(old["events"],"task_action_executed",action="CLOSE",step=post["step"],model=case["target"])
            if (old["harvested"] != [case["target"]] or not post["sim_time"] <= grasp["sim_time"] < drop["sim_time"] < finish["sim_time"]
                    or not all(any(f"{case['target']}::fruit::grasp_stem" in contact for _,contact in grasp["contacts"][str(i)])
                               for i in (1,2))):
                raise ValueError("The measured labels must lead to verified stem contact and same-fruit deposit")
        except (ValueError,KeyError) as veto:
            error = str(veto)
    inputs = fingerprints([p for p in (path,demo,actual/"scene/world.sdf",private/"rdk/mission.json") if p.is_file()])
    result = dict(job=job,status="verified" if not error else "veto",error=error,measurements=shots,stroke=checked,
                  data=str(demo) if not error else None,inputs=inputs)
    save(directory/"result.json",result)
    print(json.dumps(dict(id=job["id"],status=result["status"],reason=error,travel_m=checked and checked["travel_m"])),flush=True)
    return result


def acquire(out):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY")) != ("94","1"):
        raise RuntimeError("Use private software domain 94 for stock teacher episodes")
    protocol = out/"protocol.json"
    spec = read(protocol)
    if spec["schema"] != SCHEMA:
        raise ValueError("Expected a frozen original fruit 5/7 cohort")
    require_hashes(spec["inputs"])
    rows, inputs = [], spec["inputs"] | fingerprints([protocol])
    with simulation_slot():
        for job in spec["jobs"]:
            directory = out/"episodes"/job["id"]
            out_file = directory/"result.json"
            result = read(out_file) if out_file.is_file() else record(Path(spec["source"]),directory,job)
            if result["job"] != job:
                raise ValueError("Continue only the same registered trials, not replacement episodes")
            require_hashes(result["inputs"])
            inputs |= result["inputs"] | fingerprints([out_file])
            rows.append(result)
    counts = Counter(f"{r['job']['split']}_{r['status']}" for r in rows)
    save(out/"verified_pair_bank.json",dict(schema=SCHEMA,inputs=inputs,cases=rows,counts=counts))
    print(json.dumps(dict(registered=len(rows),counts=counts)),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("freeze","record"))
    parser.add_argument("--root",type=lambda s:Path(s).resolve(),required=True)
    parser.add_argument("--survey",type=lambda s:Path(s).resolve())
    args = parser.parse_args()
    freeze(args.survey,args.root) if args.mode == "freeze" else acquire(args.root)
