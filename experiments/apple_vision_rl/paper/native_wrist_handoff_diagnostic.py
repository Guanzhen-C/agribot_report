"""Test the unchanged VLA after a single separately recorded noncontact initialization."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..continuous_chunk import MAX_JOINT_AGE_NS
from ..continuous_dataset import age_allowed,sha256
from ..continuous_joint_observation import index_frames
from ..continuous_time_scaling import compile_timed_prefix
from ..native_joint_chunk import NativeChunk
from ..native_joint_policy_wire import cert_solver,check_certificate
from ..parked_scene import FINGERS,JOINTS
from . import continuous_orchard_live as live,orchard_physical_pick as physical
from . import orchard_vla_recovery_capture as recover,wrist_context_guarded_live as wrist
from .approach_capture import fingerprints,require_hashes
from .continuous_receding_check import wait_for_still
from .joint_stations import read,save
from .route_vla_stop import recorded_commands


def enrolled(a):
    source=a.witness
    original=read(source)
    scene=source.parent/"scene/vehicle.urdf"
    tape=source.parent/"continuous"/original["site"]/"samples.jsonl"
    rows=index_frames(tape)
    grip=round(original["grip"]["sim_s"]*1e9)
    on_contact=max((r for ns,r in rows.items() if 0<=grip-ns<=125_000_000 and
                    age_allowed(r,"feedback_ns",MAX_JOINT_AGE_NS)),key=lambda r:r["feedback_ns"])
    reference=np.asarray(on_contact["measured"][:3])
    plant=NativeChunk(scene).arm
    eligible=[]
    for t,row in rows.items():
        gap=float(row["measured"][7])
        q=np.asarray(row["measured_joints"])
        distance=float(np.linalg.norm(np.asarray(row["measured"][:3])-reference))
        lower=float(np.min(np.r_[q[:6]-plant.lower,plant.upper-q[:6]]))
        if (grip-8e9<=t<=grip-300_000_000 and .025<distance<.12 and
                gap>=.015 and lower>.024 and age_allowed(row,"feedback_ns",MAX_JOINT_AGE_NS)):
            eligible.append((abs(distance-a.distance),t,distance,q))
    if not eligible:
        raise ValueError("No measured pre-contact open-jaw posture matches the original physical demonstration")
    _,stamp,range_m,joints=min(eligible,key=lambda r:(r[0],r[1]))
    files=[source,scene,tape,Path(__file__)]
    pins=original["inputs"]|original["evidence"]|fingerprints(files)
    require_hashes(pins)
    return dict(site=original["site"],archive_base=original["base_in_world"],source=str(source),
          source_urdf=str(scene),source_stamp_ns=stamp,initial_gap_m=float(joints[-2:].sum()),range_at_enrollment_m=range_m,
          joints=joints.tolist(),inputs=pins)


def observed_contacts(root):
    rows=recorded_commands(root/"native_gripper_contact.jsonl")
    if not rows:
        raise RuntimeError("Missing observed physical contact stream before the VLA handoff")

    def target(name):
        return name.endswith(("::fruit_body","::grasp_stem")) or "orchard_geometry::" in name

    for row in rows:
        for p,q,*_ in row["contacts"]:
            if ("::manipulator_" in p and target(q)) or ("::manipulator_" in q and target(p)):
                return True
    return False


def verify(root):
    stage=read(root/"handoff.json")
    result=read(root/"joint_state_trial.json")
    scope=read(root/"native_joint_lineage.json")
    proof=scope["inputs"]|stage["inputs"]|fingerprints([root/"handoff.json",root/"arm_commands.jsonl"])
    require_hashes(proof)
    calls=recorded_commands(root/"arm_commands.jsonl")
    previous=[r for r in calls if r["sim_time_ns"]<=stage["boundary_ns"]]
    policy=[r for r in calls if r["sim_time_ns"]>stage["boundary_ns"]]
    if len(previous)!=stage["initialization_publications"] or len(policy)!=scope["issued"]:
        raise ValueError("The actuator log is not partitioned exactly into initialization and VLA publications")
    req=recorded_commands(root/"native_joint_requests.jsonl")
    urdf=root/"scene/vehicle.urdf"
    plant=NativeChunk(urdf)
    bounds=live.limits(urdf)
    cursor,checked=0,0
    for file in sorted(root.glob("chunk_????_candidates.json")):
        batch=read(file)
        index=batch["selected"]
        stem=file.name.removesuffix("_candidates.json")
        chunk=read(root/(stem+".json"))
        with np.load(root/(stem+".npz"),allow_pickle=False) as data:
            pose=np.r_[data["measured"],data["joints"][:6]]
            stamp=int(data["sampled_ns"])
        if stamp<=stage["boundary_ns"]:
            raise ValueError("The VLA must get strictly new sensor readings after initialization")
        if chunk.get("issued"):
            forecast=req[cursor+index]
            action=np.asarray(forecast["tcp_actions"])
            native=check_certificate(plant,pose,action,forecast["predicted_joints"])
            msg=policy[checked]
            found=np.asarray(msg["positions"])
            estimate=compile_timed_prefix(pose[:8],action,stamp,stamp,found[0],*bounds,
                cert_solver(pose[:8],action,native),lambda _:True,plant.arm.pose)
            n=1+sum(r["ticks"] for r in chunk["execution"]["segments"])
            if (msg["joint_names"]!=JOINTS+FINGERS or msg["sim_time_ns"]<stamp or len(found)!=n or
                    not np.allclose(found,estimate.samples[:n],rtol=0.,atol=1.e-9) or
                    not np.allclose(msg["delays_sec"],np.r_[estimate.delays[:n-1],0.],rtol=0.,atol=1.e-9)):
                raise ValueError("An original actuator publication changed the VLA prefix after handoff")
            checked+=1
        cursor+=batch["count"]
    if checked!=len(policy) or cursor!=len(req):
        raise ValueError("Not all actual policy publications and candidates were verified")
    return dict(actions_verified=checked,physically_gripped=result["physically_gripped"],
         physically_broken=result["physically_broken"],stable_deposit=result["stable_deposit"],
         stow_verified=result["stow_verified"],scope="After one staged joint start only; not a cold launch or a route.",
         inputs=proof)


def run(a):
    if (os.getenv("ROS_DOMAIN_ID"),os.getenv("ROS_LOCALHOST_ONLY"))!=("97","1") or os.getenv("ROS_DISCOVERY_SERVER"):
        raise RuntimeError("The initialization diagnostic is confined to a private software Gazebo domain")
    seed=enrolled(a)
    benchmark=physical.witnessed_reference(a.reference,a.bench)
    if benchmark["site"]!=seed["site"] or np.linalg.norm(np.asarray(benchmark["park"][:2])-seed["archive_base"][:2])>.06:
        raise ValueError("The historical noncontact posture must come from this original fruit and parked station")
    if a.enroll_only:
        print(json.dumps({k:v for k,v in seed.items() if k!="inputs"}),flush=True)
        return
    observed,store=live.observed_arm,live.save

    def tracked(engine):
        class ParkedStart(observed(engine)):
            staged=False

            def transit_hold(self,enabled):
                super().transit_hold(enabled)
                if enabled:
                    return
                if self.staged or not self.parking_engaged or self.report.get("physical_can") is not False:
                    raise RuntimeError("Only one initialization may occur on a fixed software-only base")
                self.staged=True
                urdf=a.output/"scene/vehicle.urdf"
                if sha256(urdf)!=sha256(Path(seed["source_urdf"])):
                    raise ValueError("The tool and actuator geometry changed")
                native=NativeChunk(urdf)
                expected=np.asarray(seed["joints"])
                self.environment(self.wait_observation())
                goal=self.state([*expected[:6],*recover.joints(self)[-2:]])
                teacher=physical.teacher_class(engine,native.arm)
                teacher.execute(self,self.plan(self.state(),goal))
                recover.checked_jaw(self,float(expected[-2:].mean()))
                wait_for_still(self)
                boundary=self.get_clock().now().nanoseconds
                actual=recover.joints(self)
                if (np.max(abs(actual[:6]-expected[:6]))>.018 or
                        abs(actual[-2:].sum()-expected[-2:].sum())>.0015 or
                        observed_contacts(a.output) or any(x.get("event") in ("established_grip","break") for
                                                          x in recorded_commands(a.output/"stem_trace.jsonl"))):
                    raise RuntimeError("The original pre-contact handoff cannot be reproduced without contact")
                calls=recorded_commands(a.output/"arm_commands.jsonl")
                save(a.output/"handoff.json",dict(seed=seed|{"inputs":{}},actual=actual.tolist(),
                    initialization_publications=len(calls),boundary_ns=boundary,inputs=seed["inputs"]))
        return ParkedStart

    def annotate(path,doc):
        if path.name=="protocol.json":
            doc |= dict(inputs=doc["inputs"]|seed["inputs"],diagnostic_warm_start=True,
                scope="Off-line measured joint initialization precedes the VLA; no assistance thereafter.")
        return store(path,doc)

    a.use="park"
    with patch.object(live,"observed_arm",tracked),patch.object(live,"save",annotate):
        wrist.run(a)
    if (a.output/"handoff.json").exists():
        audit=verify(a.output)
        save(a.output/"verified_after_handoff.json",audit)
        print(json.dumps({k:v for k,v in audit.items() if k!="inputs"}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("reference","witness","bench","fit","fixed-plugin","output"):
        p.add_argument("--"+arg,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--distance",type=float,choices=(.045,.075,.10),default=.045)
    p.add_argument("--chunks",type=int,choices=range(1,129),default=128)
    p.add_argument("--enroll-only",action="store_true")
    run(p.parse_args())
