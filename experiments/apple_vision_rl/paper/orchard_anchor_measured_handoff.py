"""Use a fixed recertified approach and replan each open view leg from feedback."""

import argparse
from collections import deque
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .collect import simulation_slot
from .contact_protocol import CLOSE_M, OPEN_M
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_anchor_native_handoff import FRESH_NS, JAW_M, ROLES, SCHEMA
from .orchard_anchor_route_audit import readout
from .orchard_anchor_route_bank import STAGE_M, T_SIM_NS, T_WALL_NS, isolated, measured, routes
from .stem_match_plan import comparable, pose_gap
from .stem_transport_data import rgbd


REVISION = "recertified-angle-fresh-leg-feedback-v71"
ATTEMPTS = 3
FRAME_RESERVE_S = 1.24 / 3.
MOTION_RESERVE_S = .31


def freeze(previous, reference, out):
    p = previous/"protocol.json"
    q = reference/"protocol.json"
    original, cfg = read(p),read(q)
    if (cfg["schema"]!=SCHEMA or not cfg.get("native_reference_reissue") or
            cfg["job"]!=original["job"] or tuple(cfg["roles"])!=ROLES or cfg.get("motion_revision")):
        raise ValueError("Start from the sealed native reference and two original motion vetoes")
    signed = cfg["inputs"]|original["inputs"]|fingerprints([p,q,Path(__file__)])
    find = []
    for role in ROLES:
        event = previous/role/"harvest.json"
        h = read(event)["events"]
        proof, = [e for e in h if e["event"]=="chain_candidate_verified" and e["labels"]==[1,1,1,1]]
        if not unique(h,"native_anchor_failed") or unique(h,"native_anchor_ramp_issued"):
            raise ValueError("Only original pre-observation vetoes supply the common angle")
        find.append(proof["angle"])
        signed |= fingerprints([event])
    if find[0]!=find[1]:
        raise ValueError("Do not compare a different grasp direction")
    require_hashes(signed)
    out.mkdir(parents=True,exist_ok=False)
    save(out/"protocol.json",cfg|dict(inputs=signed,motion_revision=REVISION,approach_angle=find[0],
         max_same_angle_attempts=ATTEMPTS,scope="Same software-only annotated tree and guarded native VLA. "
         "Exact full-chain direction, measured short-leg replanning, unchanged terminal criteria."))
    print(json.dumps(dict(angle=find[0],same_angle_attempts=ATTEMPTS)),flush=True)


def reserve_s(seconds, remaining_frames):
    """Only planning duration forecasts enter the admission; measured time stays on the same clock."""
    return sum(v+MOTION_RESERVE_S for v in seconds if v is not None)+max(0,remaining_frames)*FRAME_RESERVE_S


def dispatched_joint_gap(want, have):
    a,b = (dict(zip(s.joint_state.name,s.joint_state.position,strict=True)) for s in (want,have))
    if a.keys()!=b.keys():
        raise RuntimeError("Planner and feedback must address the same joints")
    return max(abs(a[j]-b[j]) for j in a)


def recertify(chain, model, angle):
    arm, checks = chain.arm,chain.checks
    arm.environment(arm.wait_observation())
    checks.target,checks.grasp,checks.stem,_ = chain.read_target(model)
    if not checks.has_world_object(model):
        raise RuntimeError("The registered fruit is not present in the current collision scene")
    for attempt in range(1,ATTEMPTS+1):
        checks.inspect_start(arm.state())
        receipt = checks.check(*angle)
        arm.event("chain_candidate_verified",model=model,angle=list(angle),rank=1,planning_attempt=attempt,
                  repeat=attempt>1,source="same registered direction; no fallback",**receipt)
        if receipt["labels"]==[1,1,1,1]:
            return checks.last_staging
        reason = receipt["details"].get("stow_after_release","")
        if receipt["labels"]!=[1,1,1,0] or reason not in ("motion planning code -2","motion planning code -6"):
            break
    raise RuntimeError("The locked direction does not pass all live full-chain checks")


def actor_class(cfg, role, out, optical):
    from agribot_hil_apple.harvest import pose
    from task_vla_rollout import WholePick
    from task_vla_wire import Action
    from .approach_trial import snapshot
    from .chain_oracle import finish_state
    from .chain_sweep import PREGRASP_DISTANCE
    from .orchard_deadline_harvest import matching_state, plan_duration

    locked = cfg["expected"]

    class MeasuredRoute(WholePick):
        anchor_frames = ()
        verified_frame = None

        def verified_pose(self, goal, base):
            arm = self.arm
            current = arm.wait_observation()["base_in_world"]
            tcp = measured(arm)
            if (not comparable(tcp,current,goal,base) or not arm.parking_engaged or
                    arm.transit_status is not False or max(abs(v-1.)*OPEN_M for v in arm.opening())>.0004):
                raise RuntimeError("The measured tool, base or free open jaws left the checked envelope")
            return tcp

        def verify_axis(self, latest):
            reading, distances = readout([*self.anchor_frames,latest],locked,optical)
            age = self.arm.get_clock().now().nanoseconds-self.anchor_frames[0]["stamp"]
            valid = 0<age<=FRESH_NS and reading["valid"] and abs(reading["offset_m"])<=JAW_M
            self.arm.event("native_anchor_gate",mode=role,frame=latest["path"],stage_stamp_ns=latest["stamp"],
                           anchor_frames=[r["path"] for r in self.anchor_frames],
                           estimate=reading,distances_m=distances,age_s=age*1e-9,passed=bool(valid))
            if not valid:
                raise RuntimeError("The measured anchor pair does not verify the unchanged closure corridor")
            self.verified_frame = latest

        def advance(self):
            arm = self.arm
            checks = self.paper_chain.checks
            base = arm.wait_observation()["base_in_world"]
            pre = [*self.target,*self.q]
            origin = [*(self.target+STAGE_M*self.direction),*self.q]
            terminal = [*(self.target+PREGRASP_DISTANCE*self.direction),*self.q]
            if any(not comparable(w,base,locked[k],locked["base"]) for w,k in
                   ((origin,"origin"),(terminal,"terminal"))):
                raise RuntimeError("Native stage differs from the registered acquisition pose")
            self.verified_pose(pre,base)

            def new_leg(start, goal):
                if not checks.valid(start).valid:
                    raise RuntimeError("Collision at measured open trajectory start")
                leg = arm.cartesian(start,pose(goal[:3],goal[3:]))
                return leg,plan_duration(leg)

            def send(start, leg):
                newest = arm.state()
                if not matching_state(start,newest) or not checks.valid(newest).valid:
                    raise RuntimeError("Newest feedback drifted from the collision-checked leg")
                arm.execute(leg)
                return newest

            before = arm.state()
            lead,_ = new_leg(before,origin)
            send(before,lead)
            self.verified_pose(origin,base)
            plan = routes(origin,terminal)[role][:3]
            clock = lambda:arm.get_clock().now().nanoseconds
            begin,wall = clock(),time.monotonic_ns()

            def budget(seconds, frames, segment):
                cost = reserve_s(seconds,frames)
                used = clock()-begin
                slack = (T_SIM_NS-used)*1e-9-cost
                arm.event("native_observation_budget",role=role,segment=segment,elapsed_s=used*1e-9,
                          reserve_s=cost,slack_s=slack)
                if used<0 or slack<0. or time.monotonic_ns()-wall>=T_WALL_NS:
                    raise RuntimeError("No time for the checked observation and remaining terminal exposure")

            forecast, state = [],arm.state()
            for i,p in enumerate(plan):
                if i==0 and role=="forward":
                    forecast.append(None)
                else:
                    path,d = new_leg(state,p)
                    forecast.append(d)
                    state = finish_state(path,state)
            budget(forecast,3,-1)
            stamp, frames = (-1,-1),[]
            for i,target in enumerate(plan):
                if i==0 and role=="forward":
                    budget(forecast[1:],3,i)
                else:
                    seed = arm.state()
                    fresh, seconds = new_leg(seed,target)
                    budget([seconds,*forecast[i+1:]],3-i,i)
                    live = send(seed,fresh)
                    arm.event("native_observation_leg_replanned",role=role,index=i,
                              joints=list(seed.joint_state.name),planned_from=list(seed.joint_state.position),
                              dispatched_from=list(live.joint_state.position),
                              max_start_gap=dispatched_joint_gap(seed,live),checked_target=target)
                self.verified_pose(target,base)
                file = out/f"anchor_{i}.npz"
                raw = snapshot(self,file,target[:3],stamp)
                stamp = raw["matched_ns"]
                frames.append(rgbd(file))
            observed = max(stamp)-begin
            if observed>T_SIM_NS or time.monotonic_ns()-wall>T_WALL_NS:
                raise RuntimeError("The observed terminal exposure exceeded the original time bound")
            self.anchor_frames = tuple(frames[:2])
            arm.event("native_anchor_route_measured",role=role,elapsed_s=observed*1e-9,
                      frames=[f["path"] for f in frames])
            self.verify_axis(frames[2])
            self.phase = "at_stem"
            return False

        def observe(self, step, suffix="", after=None):
            result = super().observe(step,suffix,after)
            if self.phase=="at_stem":
                self.verify_axis(rgbd(self.directory/"raw"/f"step_{step:02d}{suffix}.npz"))
            return result

        def execute(self, action):
            if action==Action.PREGRASP:
                finder = self.paper_chain.scout_and_rank
                self.paper_chain.scout_and_rank = lambda model:recertify(self.paper_chain,model,cfg["approach_angle"])
                try:
                    return super().execute(action)
                finally:
                    self.paper_chain.scout_and_rank = finder
            if action==Action.ADVANCE and self.phase=="pregrasp":
                return self.advance()
            if action!=Action.CLOSE:
                return super().execute(action)
            arm, latest = self.arm,self.verified_frame
            if (latest is None or pose_gap(measured(arm),latest["tcp"])[0]>.0008 or not arm.parking_engaged or
                    arm.transit_status is not False):
                raise RuntimeError("The native CLOSE cannot use a stale pose or restrained jaws")
            raw = arm.send_samples
            def gated(names, commands, delays):
                closing = len(names)==8 and np.allclose(commands[-1][-2:],CLOSE_M,atol=1e-8,rtol=0)
                age = arm.get_clock().now().nanoseconds-self.anchor_frames[0]["stamp"]
                if closing and not 0<age<=FRESH_NS:
                    raise RuntimeError("The native ramp would use stale measured anchors")
                if closing:
                    arm.event("native_anchor_ramp_issued",age_s=age*1e-9,checked_sensor=latest["path"])
                return raw(names,commands,delays)
            arm.send_samples = gated
            try:
                return super().execute(action)
            finally:
                arm.send_samples = raw

    return MeasuredRoute


def worker(root, role, out):
    import rclpy
    import torch
    from agribot_hil_apple.harvest import FINGERS, JOINTS, world_to_base
    from full_local import TaskHarvester, nsec, prepare, start_stack, record_video
    from vla_wire import connect_vla
    from .contact_trial import add_validation_group
    from .orchard_cylindrical_center import load_fit
    from .stem_view_trial import light_private_world

    isolated()
    cfg = read(root/"protocol.json")
    if cfg["schema"]!=SCHEMA or cfg.get("motion_revision")!=REVISION or role not in cfg["roles"]:
        raise ValueError("Expected a registered measured-state handoff")
    require_hashes(cfg["inputs"])
    job = cfg["job"]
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
    path = scene/"rdk/mission.json"
    settings = read(path)|dict(paper_pregrasp_retry=True)
    path.write_text(json.dumps(settings,indent=2)+"\n")
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    torch.set_num_threads(2)
    actor = actor_class(cfg,role,out,load_fit(Path(cfg["calibration"])))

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

    rclpy.init()
    try:
        with ExitStack() as stack:
            native = stack.enter_context(connect_vla(Path(cfg["adapter"]),out/"vla.log",whole_task=True))
            if native.metadata["adapter_sha256"]!=cfg["inputs"][cfg["adapter"]]:
                raise ValueError("Native VLA checkpoint changed")
            start_stack(stack,scene,out,True)
            stack.enter_context(record_video(out))
            arm = TaggedArm(native)
            try:
                arm.wait_observation()
                arm.parking_fixture(True)
                arm.transit_hold(False)
                arm.fingers(OPEN_M)
                target, = arm.candidates()
                actor(arm,target,"left",out/"whole_task").run()
                data = arm.wait_observation()
                fruit = next(f for f in data["fruits"] if f["model"]==model)
                at = np.asarray(fruit["socket_in_world"])+Rotation.from_quat(fruit["orientation_in_world"]).apply([0.,0.,-.032])
                center = world_to_base(at,data["base_in_world"])
                inside = bool(-.15<center[0]<.03 and abs(center[1])<.14 and .22<center[2]<.32)
                if not inside or arm.report["harvested"]!=[model]:
                    raise RuntimeError("The correct fruit was not in the tray after native STOW")
                save(out/"completed.json",dict(role=role,site=job["site"],model=model,inside=inside,
                     center_in_base=center.tolist(),stationary=True,physical_can=False))
            except (RuntimeError,ValueError,TimeoutError) as exc:
                arm.event("native_anchor_failed",error=str(exc))
                raise
            finally:
                if arm.parking_engaged and not arm.report.get("held_fruit"):
                    arm.parking_fixture(False)
                arm.destroy_node()
    finally:
        rclpy.try_shutdown()


def batch(root):
    isolated()
    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    with simulation_slot():
        for role in cfg["roles"]:
            out = root/role
            req = [sys.executable,"-m",__spec__.name,"worker","--root",str(root),"--role",role,"--output",str(out)]
            with out.with_suffix(".log").open("x") as log:
                p = subprocess.run(req,stdout=log,stderr=subprocess.STDOUT,check=False,
                                   env=dict(os.environ,ROS_LOG_DIR=str(root/"ros")))
            save(out.with_suffix(".json"),dict(role=role,argv=req,process_exit=p.returncode))
            print(json.dumps(dict(role=role,exit=p.returncode)),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","batch","worker"))
    for k in ("previous","reference","root","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--role",choices=ROLES)
    a = p.parse_args()
    if a.command=="freeze":
        freeze(a.previous,a.reference,a.root)
    elif a.command=="batch":
        batch(a.root)
    else:
        worker(a.root,a.role,a.output)
