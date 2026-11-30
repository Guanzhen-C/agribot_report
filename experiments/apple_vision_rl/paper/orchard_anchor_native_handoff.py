"""Test a measured open anchor route under the original stationary VLA action loop."""

import argparse
from collections import deque
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .collect import simulation_slot
from .contact_protocol import CLOSE_M, OPEN_M
from .joint_stations import read, save
from .orchard_anchor_route_audit import VERIFIED, readout
from .orchard_anchor_route_bank import STAGE_M, T_SIM_NS, T_WALL_NS, isolated, measured, routes
from .stem_match_plan import comparable, pose_gap
from .stem_transport_data import rgbd


SCHEMA = "anchor-route-native-stationary-v70"
TREE = 137
ROLES = ("forward","aimed_minus")
JAW_M = .0004
FRESH_NS = 10_000_000_000


def freeze(source, bank, optics, adapter, out):
    proof, acquisition = read(source),read(bank)
    if proof["schema"]!=VERIFIED or proof["inputs"].get(str(bank))!=fingerprints([bank])[str(bank)]:
        raise ValueError("Expected the physical reissued anchor evidence")
    row, = [x for x in proof["rows"] if x["tree"]==TREE and x["profile"]=="natural"]
    f, s = (row["options"][name] for name in ROLES)
    if any(x["status"]!="measured" for x in (f,s)) or f["useful"] or not s["useful"]:
        raise ValueError("Choose the registered failure and successful side from the same native scene")
    signed = proof["inputs"]|acquisition["inputs"]|fingerprints([source, bank, optics, adapter, Path(__file__)])
    require_hashes(signed)
    job, = [x for x in acquisition["jobs"] if x["tree"]==TREE]
    out.mkdir(parents=True,exist_ok=False)
    save(out/"protocol.json",dict(schema=SCHEMA,inputs=signed,job=job,roles=ROLES,
         catalogue=acquisition["catalogue"],chain=acquisition["chain"],calibration=str(optics),adapter=str(adapter),
         expected={k:row[k] for k in ("origin","terminal","base")},
         scope="Postdiagnostic stationary, annotated target only. Same final physical and native VLA guards. "
               "No alternate collider set, no policy-training result, no driven ingress or egress."))


def worker(root, role, out):
    import rclpy
    import torch
    from scipy.spatial.transform import Rotation
    from agribot_hil_apple.harvest import FINGERS, JOINTS, pose, world_to_base
    from full_local import TaskHarvester, nsec, prepare, record_video, start_stack
    from task_vla_rollout import WholePick
    from task_vla_wire import Action
    from vla_wire import connect_vla
    from .approach_trial import snapshot
    from .chain_oracle import finish_state
    from .chain_sweep import PREGRASP_DISTANCE
    from .contact_trial import add_validation_group, move
    from .orchard_cylindrical_center import load_fit
    from .orchard_deadline_harvest import matching_state, plan_duration
    from .stem_view_trial import light_private_world

    cfg = read(root/"protocol.json")
    if cfg["schema"]!=SCHEMA or role not in cfg["roles"]:
        raise ValueError("No unregistered grasp or view choice is allowed")
    require_hashes(cfg["inputs"])
    job, locked = cfg["job"], cfg["expected"]
    cat = read(Path(cfg["catalogue"]))
    require_hashes(cat["fingerprints"])
    out.mkdir()
    scene = out/"scene"
    chain = dict(weights=cfg["chain"],order="learned",budget=14,ik_sec=.32,plan_sec=.75,
                 overview_first=True,ik_priority=True)
    manifest = prepare(Path(cat["source"]),scene,True,job["park"],True,wood_cache=Path(cat["wood_cache"]),
                       video=True,paper_sites=[job["site"]],paper_chain=chain)
    model, = manifest["pickup_stops"][0]["target_models"]
    light_private_world(scene/"world.sdf",model,job)
    add_validation_group(scene/"rdk/arm_moveit.yaml")
    local = scene/"rdk/mission.json"
    current_manifest = read(local)
    current_manifest["paper_pregrasp_retry"] = True
    local.write_text(json.dumps(current_manifest,indent=2)+"\n")
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    torch.set_num_threads(2)
    axes = load_fit(Path(cfg["calibration"]))

    class TaggedArm(TaskHarvester):
        def __init__(self, policy):
            self.recent_joints = deque(maxlen=20)
            super().__init__(scene/"rdk",out,policy,0.,"left")

        def receive_joints(self, msg):
            super().receive_joints(msg)
            stamp = nsec(msg.header.stamp)
            if all(n in msg.name for n in JOINTS+FINGERS) and (
                    not self.recent_joints or stamp>self.recent_joints[-1][0]):
                self.recent_joints.append((stamp,[float(self.joints[n]) for n in JOINTS+FINGERS]))

    class CheckedNative(WholePick):
        anchor_frames = ()
        verified_frame = None

        def verify(self, latest):
            estimate,dist = readout([*self.anchor_frames,latest],locked,axes)
            age = self.arm.get_clock().now().nanoseconds-self.anchor_frames[0]["stamp"]
            allowed = (0<age<=FRESH_NS and estimate["valid"] and abs(estimate["offset_m"])<=JAW_M)
            self.arm.event("native_anchor_gate",mode=role,frame=latest["path"],stage_stamp_ns=latest["stamp"],
                           anchor_frames=[v["path"] for v in self.anchor_frames],
                           estimate=estimate,distances_m=dist,age_s=age*1e-9,passed=bool(allowed))
            if not allowed:
                raise RuntimeError("The measured anchor pair does not verify the unchanged closure corridor")
            self.verified_frame = latest

        def advance(self):
            arm = self.arm
            base0 = arm.wait_observation()["base_in_world"]
            origin = [*(self.target+STAGE_M*self.direction),*self.q]
            terminal = [*(self.target+PREGRASP_DISTANCE*self.direction),*self.q]
            if (not comparable(origin,base0,locked["origin"],locked["base"]) or
                    not comparable(terminal,base0,locked["terminal"],locked["base"])):
                raise RuntimeError("Native stage differs from the registered acquisition pose")
            if pose_gap(measured(arm),[*self.target,*self.q])[0]>.0015:
                raise RuntimeError("The measured pregrasp changed before route selection")
            move(arm,np.asarray(origin[:3]),origin[3:])
            plan = routes(origin,terminal)[role][:3]
            at = lambda:arm.get_clock().now().nanoseconds
            begin,first_wall = at(),time.monotonic_ns()
            legs, seed = [],arm.state()
            budget = 1.24
            for i, p in enumerate(plan):
                leg = None if i==0 and role=="forward" else arm.cartesian(seed,pose(p[:3],p[3:]))
                legs.append((seed,leg))
                if leg is not None:
                    budget += plan_duration(leg)+.31
                    seed = finish_state(leg,seed)
            if at()-begin+round(budget*1e9)>T_SIM_NS:
                raise RuntimeError("The registered observation cannot fit the remaining simulator time")
            stamp = (-1,-1)
            snaps = []
            for i,(p,(before,leg)) in enumerate(zip(plan,legs,strict=True)):
                if not matching_state(before,arm.state()):
                    raise RuntimeError("The actual joint state does not match the checked route")
                if leg is not None:
                    arm.execute(leg)
                b = arm.wait_observation()["base_in_world"]
                if (not comparable(measured(arm),b,p,base0) or not arm.parking_engaged or arm.transit_status or
                        max(abs(v-1.)*OPEN_M for v in arm.opening())>.0004):
                    raise RuntimeError("The observed pose, base or free open jaws changed")
                raw = out/f"anchor_{i}.npz"
                r = snapshot(self,raw,p[:3],stamp)
                stamp = r["matched_ns"]
                snaps.append(rgbd(raw))
            used = int(max(stamp)-begin)
            if used>T_SIM_NS or time.monotonic_ns()-first_wall>T_WALL_NS:
                raise RuntimeError("The actual VLA anchor path exceeded the bound")
            self.anchor_frames = tuple(snaps[:2])
            arm.event("native_anchor_route_measured",role=role,elapsed_s=used*1e-9,frames=[a["path"] for a in snaps])
            self.verify(snaps[2])
            self.phase = "at_stem"
            return False

        def observe(self, step, suffix="", after=None):
            raw = super().observe(step,suffix,after)
            if self.phase=="at_stem":
                self.verify(rgbd(self.directory/"raw"/f"step_{step:02d}{suffix}.npz"))
            return raw

        def execute(self, action):
            if action==Action.ADVANCE and self.phase=="pregrasp":
                return self.advance()
            if action!=Action.CLOSE:
                return super().execute(action)
            arm = self.arm
            q = self.verified_frame
            if (q is None or pose_gap(measured(arm),q["tcp"])[0]>.0008 or not arm.parking_engaged or
                    arm.transit_status is not False):
                raise RuntimeError("The native CLOSE cannot use a stale position or a restrained gripper")
            raw = arm.send_samples

            def timed(names, samples, delays):
                age = arm.get_clock().now().nanoseconds-self.anchor_frames[0]["stamp"]
                closing = len(names)==8 and np.allclose(samples[-1][-2:],CLOSE_M,atol=1e-8,rtol=0)
                if closing and age>FRESH_NS:
                    raise RuntimeError("The physical closure ramp would start after the independent anchor deadline")
                if closing:
                    arm.event("native_anchor_ramp_issued",age_s=age*1e-9,checked_sensor=q["path"])
                return raw(names,samples,delays)
            arm.send_samples = timed
            try:
                return super().execute(action)
            finally:
                arm.send_samples = raw

    rclpy.init()
    try:
        with ExitStack() as stack:
            net = stack.enter_context(connect_vla(Path(cfg["adapter"]),out/"vla.log",whole_task=True))
            if net.metadata["adapter_sha256"]!=cfg["inputs"][cfg["adapter"]]:
                raise ValueError("Native weights changed")
            start_stack(stack,scene,out,True)
            stack.enter_context(record_video(out))
            arm = TaggedArm(net)
            try:
                arm.wait_observation()
                arm.parking_fixture(True)
                arm.transit_hold(False)
                arm.fingers(OPEN_M)
                target, = arm.candidates()
                CheckedNative(arm,target,"left",out/"whole_task").run()
                data = arm.wait_observation()
                fruit = next(f for f in data["fruits"] if f["model"]==model)
                at = np.asarray(fruit["socket_in_world"])+Rotation.from_quat(fruit["orientation_in_world"]).apply([0.,0.,-.032])
                center = world_to_base(at,data["base_in_world"])
                inside = bool(-.15<center[0]<.03 and abs(center[1])<.14 and .22<center[2]<.32)
                if not inside or arm.report["harvested"]!=[model]:
                    raise RuntimeError("The correct fruit must remain in the actual tray after native STOW")
                save(out/"completed.json",dict(role=role,site=job["site"],model=model,inside=inside,
                     center_in_base=center.tolist(),stationary=True,physical_can=False))
            except (RuntimeError,TimeoutError,ValueError) as error:
                arm.event("native_anchor_failed",error=str(error))
                raise
            finally:
                if arm.parking_engaged and not arm.report.get("held_fruit"):
                    arm.parking_fixture(False)
                arm.destroy_node()
    finally:
        rclpy.try_shutdown()


def batch(root):
    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    with simulation_slot():
        for role in cfg["roles"]:
            x = root/role
            args = [sys.executable,"-m",__spec__.name,"worker","--root",str(root),"--role",role,"--output",str(x)]
            with x.with_suffix(".log").open("x") as f:
                proc = subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=False,
                                      env=dict(os.environ,ROS_LOG_DIR=str(root/"ros")))
            save(x.with_suffix(".json"),dict(role=role,argv=args,process_exit=proc.returncode))
            print(json.dumps(dict(role=role,exit=proc.returncode)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","batch","worker"))
    for k in ("source","root","bank","optics","adapter","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--role",choices=ROLES)
    a = p.parse_args()
    if a.command=="freeze":
        freeze(a.source,a.bank,a.optics,a.adapter,a.root)
    else:
        isolated()
        if a.command=="batch":
            batch(a.root)
        else:
            worker(a.root,a.role,a.output)
