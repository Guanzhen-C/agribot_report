"""Collect full offline demonstrations from poses actually visited by the original VLA."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event
import time
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_chunk import HORIZON,MAX_JOINT_AGE_NS
from ..continuous_dataset import age_allowed,read_windows,sha256
from ..continuous_joint_observation import index_frames
from ..native_joint_chunk import NativeChunk
from ..parked_scene import CAMERA,JOINTS,TCP,WRIST_FOV,wrist_orientation_in_shell
from . import collect_side_overview_demonstrations as cameras
from . import full_orchard_retimed_header_capture as headers,orchard_rehearsed_loaded_batch as rehearsed
from . import orchard_physical_pick as physical,orchard_stowed_collection as stock
from . import orchard_vla_recovery_capture as recover,orchard_wide_recovery_capture as source
from .approach_capture import fingerprints,require_hashes
from .joint_stations import read,save


SCHEMA="original-vla-visited-full-teacher-harvest-v1"


def bearing(pose,point):
    wrist=Rotation.from_quat(pose[3:7])
    ray=(wrist*wrist_orientation_in_shell()).inv().apply(point-pose[:3]-wrist.apply(CAMERA-TCP))
    dist=np.linalg.norm(point-pose[:3])
    alignment=ray[0]/max(.005,np.linalg.norm(ray))
    inside=(.02<=ray[0]<=3. and
            np.all(abs(ray[1:])<=ray[0]*np.tan(WRIST_FOV/2.)*np.array([1.,.75])))
    return dist,alignment,inside


def choose(rows,contact,plant,grip,limit):
    options=[]
    for r in rows:
        if contact is not None and r["stamp"]>=contact-150_000_000:
            continue
        q=r["joints"]
        if (np.any(q[:6]<plant.lower+.012) or np.any(q[:6]>plant.upper-.012)
                or np.max(np.abs(q[:6]-stock.STOW[:6]))<.24 or np.min(q[-2:])<.004 or
                abs(q[-1]-q[-2])>.002):
            continue
        d,h,inside=bearing(r["tcp"],grip)
        if not inside and .11<=d<=.65 and h<.92:
            options.append((r,d,h))
    selected=[]
    for r,d,h in sorted(options,key=lambda pair:(abs(pair[1]-.27)+.15*(pair[2]+1.),pair[0]["stamp"])):
        if all(abs(s["stamp"]-r["stamp"])>=900_000_000 and
                np.max(np.abs(s["joints"][:6]-r["joints"][:6]))>=.21 for s in selected):
            selected.append(r|dict(distance=float(d),heading=float(h)))
        if len(selected)==limit:
            break
    return selected


def register(a):
    original=read(a.teacher/"protocol.json")
    if original["schema"]!=stock.SCHEMA or not original.get("fixture"):
        raise ValueError("Require the original independently qualified parked teacher batch")
    pins=fingerprints([a.teacher/"protocol.json",a.manifest,Path(__file__)])|original["inputs"]
    cases=[]
    for root in a.archive:
        data=read(root/"protocol.json")
        eligible=[r for r in original["tasks"] if r["site"]==data["site"] and np.allclose(r["park"],data["park"],rtol=0.,atol=1.e-6)]
        if len(eligible)!=1:
            raise ValueError("Require the same original fruit, trial and nominal parked pose")
        case=eligible[0]
        folder=a.teacher/"trials"/case["key"]
        proof=folder/"verified_stow_to_tray.json"
        teacher=read(proof)
        if teacher["schema"]!=stock.SCHEMA or teacher["tree"]!=case["tree"]:
            raise ValueError("The teacher must be physically verified in the same original orchard")
        raw=read(folder/"physical_pick.json")
        trace=Path(teacher["episode"])/"samples.jsonl"
        touch=round(raw["grip"]["sim_s"]*1.e9)
        nearest=max((r for t,r in index_frames(trace).items()
                     if 0<=touch-t<=125_000_000 and age_allowed(r,"feedback_ns",MAX_JOINT_AGE_NS)),
                    key=lambda r:r["feedback_ns"])
        urdf=root/"scene/vehicle.urdf"
        plant=NativeChunk(urdf).arm
        if sha256(urdf)!=sha256(folder/"scene/vehicle.urdf"):
            raise ValueError("Different mounted actuator models cannot reproduce a visited pose")
        proof_ref=physical.witnessed_reference(Path(case["reference"]),Path(original["bench"]))
        policy=lambda rows,contact:choose(rows,contact,plant,np.asarray(nearest["measured"][:3]),a.per_tree)
        with patch.object(source,"select_frontier",policy):
            selected,pins_run=source.checked_packets(root,proof_ref,a.manifest)
        pins |= pins_run|teacher["signed"]|fingerprints([proof,trace,folder/"physical_pick.json",
                                                            *(r["trace"] for r in selected)])
        cases.extend(case|dict(key=f"{case['site']}_visited_{i+1:02d}",from_archive=str(r["raw"]),
                    archived_joints=r["joints"].tolist(),archived_ns=r["stamp"],
                    screening_distance_m=r["distance"],screening_heading=r["heading"])
                    for i,r in enumerate(selected))
    if len({r["tree"] for r in cases})<2:
        raise ValueError("Need two original, independent training trees in the selected posture cohort")
    require_hashes(pins)
    a.root.mkdir(parents=True,exist_ok=False)
    save(a.root/"protocol.json",original|dict(tasks=cases,inputs=pins,full_visited_schema=SCHEMA,
       scope="Actual VLA feedback poses; offline collision-checked teacher only, not autonomous harvesting."))
    print(json.dumps(dict(cases=[r["key"] for r in cases],non_visible=all(r["screening_heading"]<.92 for r in cases))),flush=True)


def verify(folder,trial):
    site=trial["site"]
    report,carried,staged=map(read,(folder/"physical_pick.json",folder/"physical_carry_verified.json",folder/"visited_stage.json"))
    require_hashes(report["inputs"]|report["evidence"]|carried["inputs"]|staged["inputs"])
    if len(report["tray_positions"])!=5 or report["site"]!=site or carried["site"]!=site:
        raise ValueError("Only a complete physical deposit can certify a full visited-state demonstration")
    headers.verify_source_holds(folder,[site])
    events=read(folder/"harvest.json")["events"]
    times=[next(e["sim_time"] for e in events if e["event"]==k) for k in stock.NATIVE_STAGES]
    if not (staged["ready_ns"]/1.e9 < times[0] < report["break_event"]["sim_s"] <
            times[1] <= report["opening"]["sim_s"] < times[2] < times[3]):
        raise ValueError("Require physical custody, actual release, stable tray and stow in order")
    tape=folder/"continuous"/site
    recorder=read(tape/"recording.json")
    if recorder["terminal_hold_observed"] is not True or recorder["source"]!=str(folder):
        raise ValueError("Recording must cover the terminal safe hold")
    entries=index_frames(tape/"samples.jsonl")
    eyes=index_frames(tape/"side_lenses.jsonl")
    start,end=(entries[t] for t in (min(entries),max(entries)))
    q=np.asarray(start["measured_joints"])
    if (start["t_ns"]<staged["ready_ns"] or np.max(abs(q[:6]-staged["joints"][:6]))>.025
            or abs(q[-2:].sum()-sum(staged["joints"][-2:]))>.0018
            or np.max(abs(np.asarray(end["measured_joints"][:6])-stock.STOW[:6]))>.045):
        raise ValueError("Staging must not be recorded as recovery; require measured start and stow")
    windows,stats=read_windows(tape,HORIZON)
    usable=[w for w in windows if w.stamp_ns in eyes]
    if (not usable or usable[0].stamp_ns/1.e9>=times[0] or
            sum(w.stamp_ns/1.e9<times[0] for w in usable)<20 or usable[-1].stamp_ns/1.e9<times[2]):
        raise ValueError("Four synchronized views must bracket the full physical task")
    raw_images=[tape/name for w in usable for name in eyes[w.stamp_ns]["frames"].values()]
    pins=fingerprints([folder/"visited_stage.json",folder/"physical_pick.json",folder/"physical_carry_verified.json",
        tape/"recording.json",tape/"samples.jsonl",tape/"side_lenses.jsonl",*raw_images,*(p for w in usable for p in w.tracks)])
    return dict(episode=str(tape),windows=len(usable),stats=stats,measured_initial_arm=q.tolist(),
                tray_witnesses=report["tray_positions"],break_sim_s=report["break_event"]["sim_s"],
                signed=pins|report["evidence"]|carried["inputs"]|staged["inputs"])


def worker(a):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("Full recoveries are recorded only in the isolated simulator")
    config=read(a.root/"protocol.json")
    require_hashes(config["inputs"])
    trial,=(c for c in config["tasks"] if c["key"]==a.key)
    out=a.root/"trials"/a.key
    ready=Event()
    initial_required=np.asarray(trial["archived_joints"])
    recorded_gap = float(initial_required[-2:].sum())
    staged_gap = float(trial.get("staging_total_gap_m",recorded_gap))
    if staged_gap!=recorded_gap and (config.get("intervention_is_training_only") is not True or
            trial.get("correction_role")!="physically_provoked_empty_close" or not .001<=staged_gap<=.008 or recorded_gap<.0164):
        raise ValueError("Only an explicitly registered offline perturbation may depart from the actual measured jaw state")
    real_select=rehearsed.trial.select
    write=stock.save

    class VisitedRecorder(cameras.SideRecorder):
        def episode(self):
            return super().episode() if ready.is_set() else None

    def restored(arm,model,angles,depth):
        if ready.is_set() or not arm.parking_engaged or arm.report.get("physical_can") is not False:
            raise RuntimeError("One parked off-target staging is allowed on the original software vehicle")
        arm.environment(arm.wait_observation())
        old=arm.state()
        original=Path(trial["from_archive"])
        archive_root=Path(trial.get("capture_root",original.parent))
        archive=archive_root/"scene/vehicle.urdf"
        current=out/"scene/vehicle.urdf"
        if (not original.is_relative_to(archive_root) or str(archive.resolve()) not in config["inputs"] or
                sha256(current)!=sha256(archive)):
            raise RuntimeError("The new parked scene differs from the VLA's mounted arm")
        desired=arm.state([*initial_required[:6],*recover.joints(arm)[-2:]])
        arm.execute(arm.plan(old,desired))
        recover.checked_jaw(arm,staged_gap/2.)
        recover.wait_sim(arm,.45)
        q=recover.joints(arm)
        if np.max(abs(q[:6]-initial_required[:6]))>.018 or abs(q[-2:].sum()-staged_gap)>.0018:
            raise RuntimeError("MoveIt could not reproduce the true previously visited seed")
        stamp=arm.get_clock().now().nanoseconds
        save(out/"visited_stage.json",dict(inputs=fingerprints([a.root/"protocol.json",original,archive,current]),
            actual_base=arm.wait_observation()["base_in_world"],ready_ns=stamp,joints=q.tolist(),source=str(original),
            recorded_gap_m=recorded_gap,intervened_gap_m=staged_gap if staged_gap!=recorded_gap else None))
        arm.event("restaged_visited_model_posture",stamp_ns=stamp,source=str(original))
        ready.set()
        # Publish a stationary checked state so the first recorded feedback precedes the actual recovery.
        arm.send_samples(JOINTS,q[None,:6],np.array([0.]))
        recover.wait_sim(arm,.25)
        return real_select(arm,model,angles,depth)

    def store(path,doc):
        if path.name=="verified_stow_to_tray.json":
            return write(path.with_name("verified_visited_to_tray.json"),doc|dict(schema=SCHEMA))
        return write(path,doc)

    actual_worker=cameras.teacher.worker

    def use_recorder(root,key):
        with patch.object(physical,"Recorder",VisitedRecorder):
            return actual_worker(root,key)

    with (patch.object(rehearsed.trial,"select",restored),patch.object(stock,"verify_pick",verify),
          patch.object(stock,"save",store),patch.object(cameras.teacher,"worker",use_recorder)):
        cameras.worker(a.root,a.key)


def campaign(a):
    data=read(a.root/"protocol.json")
    require_hashes(data["inputs"])
    (a.root/"trials").mkdir(exist_ok=True)
    (a.root/"results").mkdir(exist_ok=True)
    results=[]
    for trial in data["tasks"]:
        k=trial["key"]
        if shutil.disk_usage(a.root).free<12*1024**3:
            raise RuntimeError("Stop before starting a research recording without enough disk space")
        parent=a.root/"results"/k
        with parent.with_suffix(".log").open("x") as stream:
            run=subprocess.run([sys.executable,"-u","-m",__spec__.name,"worker","--root",str(a.root),"--key",k],
                               stdout=stream,stderr=subprocess.STDOUT,check=False)
        proof=a.root/"trials"/k/"verified_visited_to_tray.json"
        result=dict(site=trial["site"],returncode=run.returncode,proof=str(proof) if proof.is_file() else None)
        save(parent.with_suffix(".json"),result)
        results.append(result)
        print(json.dumps(result),flush=True)
    save(a.root/"summary.json",dict(results=results,verified=sum(bool(r["proof"]) for r in results)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("register","worker","campaign"))
    for name in ("root","teacher","manifest"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=name=="root")
    p.add_argument("--archive",action="append",type=lambda s:Path(s).resolve(),default=[])
    p.add_argument("--per-tree",type=int,choices=(1,2,3),default=2)
    p.add_argument("--key")
    a=p.parse_args()
    dict(register=register,worker=worker,campaign=campaign)[a.mode](a)
