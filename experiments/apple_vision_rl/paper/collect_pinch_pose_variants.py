"""Offline physical correction tapes from deliberately offset, open-jaw starts."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_dataset import sha256
from ..native_joint_chunk import NativeChunk
from ..parked_scene import JOINTS
from . import collect_visited_full_harvest as visited,native_wrist_handoff_diagnostic as held
from .approach_capture import fingerprints,require_hashes
from .joint_stations import read,save


SCHEMA="original-physical-open-pinch-pose-correction-v1"
PROFILES=((35.,.010),(26.,.008),(19.,.006))


def alternatives(arm,seed,direction):
    tip,ori=arm.pose(seed)
    plans=[]
    for tilt,shift in PROFILES:
        xyz=tip+ori.apply([direction*shift,0.,0.])
        aimed=ori*Rotation.from_rotvec([0.,0.,np.deg2rad(direction*tilt)])
        try:
            q=arm.solve(xyz,aimed,seed)
        except (RuntimeError,ValueError):
            continue
        if min(np.r_[q-arm.lower,arm.upper-q])<.035 or np.max(np.abs(q-seed))>1.1:
            continue
        plans.append(dict(roll_deg=direction*tilt,offset_m=direction*shift,joints=q.tolist()))
    return plans


def register(a):
    home=a.teacher/"protocol.json"
    batch=read(home)
    roster=read(a.manifest)
    forbidden={r["tree"] for r in roster["rows"] if r["split"]!="train"}
    allowed={(r["site"],r["tree"]) for r in roster["rows"] if r["split"]=="train"}
    pins=batch["inputs"]|fingerprints([home,a.manifest,Path(__file__),a.observer])
    tasks=[]
    for item in batch["tasks"]:
        site,tree=item["site"],item["tree"]
        if site not in a.site:
            continue
        if tree in forbidden or (site,tree) not in allowed:
            raise ValueError("No reserved orchard tree may contribute a staged correction")
        folder=a.teacher/"trials"/item["key"]
        proof=folder/"verified_stow_to_tray.json"
        doc=read(proof)
        if doc["schema"]!=visited.stock.SCHEMA or doc["tree"]!=tree:
            raise ValueError("Use the separately verified original training-tree grasp")
        seed=held.enrolled(SimpleNamespace(witness=folder/"physical_pick.json",distance=.075))
        original=visited.physical.witnessed_reference(Path(item["reference"]),Path(batch["bench"]))
        if seed["site"]!=site or not np.allclose(original["park"],item["park"],rtol=0.,atol=1.e-6):
            raise ValueError("Do not perturb any remembered posture from a different scene or park")
        arm=NativeChunk(Path(seed["source_urdf"])).arm
        options=alternatives(arm,np.asarray(seed["joints"][:6]),1 if len(tasks)%2==0 else -1)
        if not options:
            raise ValueError(f"No local legal IK variation from the real pre-contact pose at {site}")
        tasks.append(item|dict(key=f"{site}_pinch_pose",seed=seed|{"inputs":{}},variants=options))
        pins|=seed["inputs"]|doc["signed"]|original["inputs"]|fingerprints([proof])
    if len(tasks)<3 or len({r["tree"] for r in tasks})!=len(tasks) or len(tasks)!=len(set(a.site)):
        raise ValueError("Enroll at least three distinct already-verified training trees")
    require_hashes(pins)
    a.root.mkdir(parents=True,exist_ok=False)
    save(a.root/"protocol.json",batch|dict(tasks=tasks,inputs=pins,observer=str(a.observer),
        pinch_collection=SCHEMA,scope="Planned perturbations physically rendered and executed for training only. "
        "Neither VLA-visited starts nor autonomous picks. Run only on the unchanged original orchard simulator."))
    print(json.dumps(dict(trees=[r["tree"] for r in tasks],variants=[len(r["variants"]) for r in tasks])),flush=True)


def worker(a):
    from agribot_hil_apple.harvest import pose
    from moveit_msgs.srv import GetStateValidity

    if ((os.getenv("ROS_DOMAIN_ID"),os.getenv("ROS_LOCALHOST_ONLY"))!=("96","1") or
            os.getenv("ROS_DISCOVERY_SERVER")):
        raise RuntimeError("Experiments may not reach a real robot or networked ROS")
    registry=read(a.root/"protocol.json")
    require_hashes(registry["inputs"])
    trial,=(r for r in registry["tasks"] if r["key"]==a.key)
    root=a.root/"trials"/a.key
    real_select=visited.rehearsed.trial.select
    mount=visited.physical.mount_physics
    write=visited.stock.save
    ready=Event()

    class PerturbationRecorder(visited.cameras.SideRecorder):
        def episode(self):
            return super().episode() if ready.is_set() else None

    def annotate(scene,plugin,trace,stiffness):
        mount(scene,plugin,trace,stiffness)
        path=scene/"world.sdf"
        sdf=ET.parse(path)
        observer=ET.SubElement(sdf.find("world"),"plugin",name="apple_research_gripper_observer",
                               filename=registry["observer"])
        ET.SubElement(observer,"trace").text=str(root/"native_gripper_contact.jsonl")
        sdf.write(path,encoding="utf-8")

    def correct_then_pick(arm,model,angles,depth):
        if ready.is_set() or not arm.parking_engaged or arm.report.get("physical_can") is not False:
            raise RuntimeError("No repeat or motion outside the fixed software training trial")
        seed=trial["seed"]
        urdf=root/"scene/vehicle.urdf"
        original=Path(seed["source_urdf"])
        if sha256(urdf)!=sha256(original):
            raise RuntimeError("The exact mounted actuator geometry must stay unchanged")
        mounted=NativeChunk(urdf).arm
        q0=np.asarray(seed["joints"])
        xyz,R=mounted.pose(q0[:6])
        arm.environment(arm.wait_observation())
        fingers=visited.recover.joints(arm)[-2:]
        for item in trial["variants"]:
            goal=arm.state([*item["joints"],*fingers])
            if not arm.call("/check_state_validity",GetStateValidity,
                    GetStateValidity.Request(robot_state=goal,group_name="arm"),timeout=3.).valid:
                continue
            try:
                entry=arm.plan(arm.state(),goal)
                correction=arm.cartesian(goal,pose(xyz,R.as_quat()))
            except RuntimeError:
                continue
            if (not correction.points or any(np.linalg.norm(mounted.pose(k.positions)[0]-xyz)>.035
                                             for k in correction.points)):
                continue
            break
        else:
            raise RuntimeError("No original collision-checked local correction for the registered variations")
        arm.execute(entry)
        visited.recover.checked_jaw(arm,float(q0[-2:].mean()))
        visited.recover.wait_sim(arm,.45)
        q=visited.recover.joints(arm)
        tip,offset=mounted.pose(q[:6])
        angle=(R.inv()*offset).magnitude()
        if (np.max(abs(q[:6]-item["joints"]))>.018 or q[-2:].sum()<.015 or angle<.25 or
                not .003<np.linalg.norm(tip-xyz)<.020 or held.observed_contacts(root)):
            raise RuntimeError("Require measured perturbed geometry and intact open-jaw no-contact start")
        stamp=arm.get_clock().now().nanoseconds
        pins=fingerprints([a.root/"protocol.json",urdf,original,Path(__file__)])
        save(root/"visited_stage.json",dict(inputs=pins,actual_base=arm.wait_observation()["base_in_world"],
            ready_ns=stamp,joints=q.tolist(),source=seed["source"],measured_roll_rad=angle,
            measured_lateral_error_m=float(np.linalg.norm(tip-xyz)),requested_variant=item,
            scope="Offline deliberately perturbed physical start; not previously published VLA output."))
        ready.set()
        arm.send_samples(JOINTS,q[None,:6],np.array([0.]))
        visited.recover.wait_sim(arm,.25)
        corrected=arm.cartesian(arm.state(),pose(xyz,R.as_quat()))
        arm.execute(corrected)
        current=visited.recover.joints(arm)
        p,angle_end=mounted.pose(current[:6])
        ep,er=float(np.linalg.norm(p-xyz)),float((R.inv()*angle_end).magnitude())
        if ep>.005 or er>.04 or held.observed_contacts(root):
            raise RuntimeError("Local measured correction did not align the open gripper without touching the orchard")
        save(root/"joint_pose_correction.json",dict(stamp_ns=arm.get_clock().now().nanoseconds,
            terminal_translation_m=ep,terminal_angle_rad=er,terminal_joints=current.tolist()))
        return real_select(arm,model,angles,depth)

    def receipt(path,data):
        if path.name=="verified_stow_to_tray.json":
            corr=root/"joint_pose_correction.json"
            evidence=read(corr)
            stage=read(root/"visited_stage.json")
            if stage["ready_ns"]>=evidence["stamp_ns"]:
                raise ValueError("Correction must follow the authorized teaching episode start")
            pins=data["signed"]|fingerprints([corr,root/"native_gripper_contact.jsonl"])
            return write(path.with_name("verified_perturbed_to_tray.json"),data|dict(schema=SCHEMA,signed=pins))
        return write(path,data)

    base_worker=visited.cameras.teacher.worker

    def uses_recorder(top,key):
        with patch.object(visited.physical,"Recorder",PerturbationRecorder):
            return base_worker(top,key)

    with (patch.object(visited.rehearsed.trial,"select",correct_then_pick),
          patch.object(visited.physical,"mount_physics",annotate),
          patch.object(visited.stock,"verify_pick",visited.verify),patch.object(visited.stock,"save",receipt),
          patch.object(visited.cameras.teacher,"worker",uses_recorder)):
        visited.cameras.worker(a.root,a.key)


def campaign(a):
    d=read(a.root/"protocol.json")
    require_hashes(d["inputs"])
    for folder in ("trials","results"):
        (a.root/folder).mkdir(exist_ok=True)
    records=[]
    for case in d["tasks"]:
        if shutil.disk_usage(a.root).free<12*1024**3:
            raise RuntimeError("Leave enough disk for original camera data")
        k=case["key"]
        with (a.root/"results"/f"{k}.log").open("x") as log:
            done=subprocess.run([sys.executable,"-u","-m",__spec__.name,"worker","--root",str(a.root),"--key",k],
                                stdout=log,stderr=subprocess.STDOUT,check=False)
        p=a.root/"trials"/k/"verified_perturbed_to_tray.json"
        row=dict(site=case["site"],returncode=done.returncode,proof=str(p) if p.is_file() else None)
        save(a.root/"results"/f"{k}.json",row)
        records.append(row)
        print(json.dumps(row),flush=True)
    save(a.root/"summary.json",dict(records=records,successes=sum(bool(r["proof"]) for r in records)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("register","worker","campaign"))
    for k in ("root","teacher","manifest","observer"):
        parser.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    parser.add_argument("--site",action="append",default=[])
    parser.add_argument("--key")
    a=parser.parse_args()
    dict(register=register,worker=worker,campaign=campaign)[a.mode](a)
