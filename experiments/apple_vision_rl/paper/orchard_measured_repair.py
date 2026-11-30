"""Use real actuator and camera evidence to finish a deadline-checked command."""

import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .mobile_optical_synchrony import HALF_ERROR_M, best_joint_sample
from .orchard_native_direction_pair import WRIST_MODE


SCHEMA = "orchard-measured-repair-v1"
MAX_REFINEMENT_M = .0012
RECHECK_CAMERA_S = .85
WAIT_JAW_NS = 350_000_000
MAX_STAGE_REBASE_RAD = .035


def eligible_frame(history, stamp, latest_jaws):
    if not history or stamp<min(x[0] for x in history) or stamp>max(x[0] for x in history):
        return None
    return best_joint_sample(history,stamp,latest_jaws)


def gated_capture(base):
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState

    from .chain_oracle import FINGERS

    class MatchBeforeAccept(base):
        def observe(self,step,suffix="",after=None):
            arm = self.arm
            if self.phase not in ("pregrasp","at_stem") or not arm.parking_engaged or self.recording or self.close_stamp is not None:
                return super().observe(step,suffix,after)
            history = deque(maxlen=160)
            journal = self.directory/"frame_acceptance.jsonl"
            old = arm.fresh_wrist
            with journal.open("a",buffering=1) as stream:
                def joint(message):
                    values = dict(zip(message.name,message.position,strict=True))
                    if not all(k in values for k in FINGERS):
                        return
                    pair = [float(values[k]) for k in FINGERS]
                    if not np.isfinite(pair).all():
                        return
                    stamp = message.header.stamp.sec*1_000_000_000+message.header.stamp.nanosec
                    history.append((stamp,pair))
                    stream.write(json.dumps(dict(kind="joint",step=step,suffix=suffix,stamp_ns=stamp,jaws_m=pair))+"\n")

                def capture(match=None):
                    def accepted(stamp):
                        latest = [arm.joints[k] for k in FINGERS]
                        near = eligible_frame(history,stamp,latest)
                        if near is None or (match is not None and not match(stamp)):
                            return False
                        stream.write(json.dumps(dict(kind="selected",step=step,suffix=suffix,depth_stamp_ns=stamp,
                          joint_stamp_ns=near[0],joint_jaws_m=near[1],measured_jaws_m=latest,
                          ready_through_ns=max(a[0] for a in history)))+"\n")
                        return True

                    return old(accepted)

                sub = arm.create_subscription(JointState,"/joint_states",joint,qos_profile_sensor_data)
                arm.fresh_wrist = capture
                try:
                    return super().observe(step,suffix,after)
                finally:
                    arm.fresh_wrist = old
                    arm.destroy_subscription(sub)

    return MatchBeforeAccept


def deltas(expected, measured):
    a,b = (dict(zip(x.joint_state.name,x.joint_state.position,strict=True)) for x in (expected,measured))
    if a.keys()!=b.keys():
        raise RuntimeError("The measured and certified arms use different joints")
    return {n:float(b[n]-a[n]) for n in a}


def measured_advance(bridge, base, config):
    from agribot_hil_apple.harvest import pose
    import rclpy

    from .chain_oracle import FINGERS
    from .contact_protocol import OPEN_M
    from .orchard_deadline_harvest import DISPLACEMENT_S, TERMINAL_S, matching_state, plan_duration
    from .stem_match_plan import pose_gap

    class LiveAdvance(bridge(base,config)):
        _next_is_advance = False

        def _check_budget(self,phase,remaining_s):
            result = super()._check_budget(phase,remaining_s)
            if phase=="advance":
                self._next_is_advance = True
            return result

        def _move_checked(self,path,start,target,quat,park):
            if not self._next_is_advance:
                return super()._move_checked(path,start,target,quat,park)
            self._next_is_advance = False
            arm,checks = self.arm,self.paper_chain.checks
            first = arm.state()
            difference = deltas(start,first)
            begin = arm.get_clock().now().nanoseconds
            a = dict(phase="terminal_advance",planned_start_delta=difference,model=self.model)
            if matching_state(start,first) and all(abs(arm.joints[j]-OPEN_M)<=HALF_ERROR_M for j in FINGERS):
                arm.event("orchard_measured_advance",used_replan=False,**a)
                return super()._move_checked(path,start,target,quat,park)
            pose0 = self.current()
            if (self.phase!="pregrasp" or not arm.parking_engaged or self.close_stamp is not None or
                    self.recording or max(abs(v) for k,v in difference.items() if k not in FINGERS)>MAX_STAGE_REBASE_RAD):
                arm.event("orchard_measured_advance",used_replan=False,reason="Outside staged repair envelope",**a)
                raise RuntimeError("Measured staging is outside the checked repair envelope")
            end = time.monotonic()+.75
            while not all(abs(arm.joints[j]-OPEN_M)<=HALF_ERROR_M for j in FINGERS):
                if time.monotonic()>=end or arm.get_clock().now().nanoseconds-begin>=WAIT_JAW_NS:
                    arm.event("orchard_measured_advance",used_replan=False,reason="Jaws remained outside the original range",**a)
                    raise RuntimeError("The real jaws did not reopen before measured-state recertification")
                rclpy.spin_once(arm,timeout_sec=.02)
            measured = arm.state()
            settled = self.current()
            pos,rot = pose_gap(pose0,settled)
            body,yaw = pose_gap(park,arm.wait_observation()["base_in_world"])
            if pos>.0008 or rot>.01 or body>.004 or yaw>.015 or not checks.valid(measured).valid:
                arm.event("orchard_measured_advance",used_replan=False,reason="Measured pose failed the stationary or collision gate",**a)
                raise RuntimeError("Measured staging cannot be rebased safely")
            replacement = arm.cartesian(measured,pose(target,quat))
            reserved = plan_duration(replacement)+DISPLACEMENT_S+TERMINAL_S
            self._check_budget("rebased_advance",reserved)
            actual,end_error = super()._move_checked(replacement,measured,target,quat,park)
            arm.event("orchard_measured_advance",used_replan=True,begin_ns=begin,end_ns=arm.get_clock().now().nanoseconds,
                      end_error_m=end_error,measured_start=list(measured.joint_state.position),reserved_s=reserved,**a)
            return actual,end_error

    return LiveAdvance


def bounded_refinement(base):
    from scipy.spatial.transform import Rotation

    from .orchard_deadline_harvest import AFTER_ALIGN_S, plan_duration
    from .stem_match_plan import pose_gap
    from .stem_transport_centered import TOLERANCE_M
    from .stem_transport_mobile import TrackedRollout

    class Refined(base):
        def realign(self):
            # This calls the original measured first move, including its improvement and revert logic.
            TrackedRollout.realign(self)
            arm = self.arm
            first = unique(arm.report["events"],"paper_stem_mobile_axis")
            evidence = self.evidence()
            estimate = self.infer(evidence) if evidence is not None else dict(valid=False)
            offset = estimate.get("offset_m")
            here = self.current()
            same = evidence is not None and pose_gap(here,evidence["tcp"])[0]<.0008
            passed = same and estimate["valid"] and abs(offset)<=TOLERANCE_M
            if (first and first["accepted"] and not passed and same and estimate["valid"] and
                    TOLERANCE_M<abs(offset)<=MAX_REFINEMENT_M and not self.recording and self.close_stamp is None and
                    arm.parking_engaged and self.phase=="at_stem" and not arm.report.get("held_fruit")):
                body = Rotation.from_quat(here[3:])
                target = here[:3]+body.apply([0.,offset,0.])
                trajectory = self.trajectory(target,here[3:])
                self._check_budget("residual_refinement",plan_duration(trajectory)+RECHECK_CAMERA_S+AFTER_ALIGN_S)
                arm.execute(trajectory)
                step,_,wrist,overview = self.axis_frame
                self.observe(step,"_measured_residual_recheck",after=(wrist,overview))
                fresh = self.evidence()
                verdict = self.infer(fresh) if fresh is not None else dict(valid=False)
                movement = body.inv().apply(self.current()[:3]-here[:3])
                metrics = dict(shift_local_m=movement.tolist(),requested_m=offset,previous=estimate,
                               previous_frame=evidence["frame"],previous_sha256=evidence["sha256"])
                if fresh is not None:
                    drift = pose_gap(fresh["base"],evidence["base"])
                    passed = bool(verdict["valid"] and abs(verdict["offset_m"])<=TOLERANCE_M and
                                  offset*movement[1]>0 and abs(movement[1])>=.25*abs(offset) and
                                  np.linalg.norm(movement[[0,2]])<.0008 and drift[0]<.004 and drift[1]<.015 and
                                  pose_gap(self.current(),fresh["tcp"])[0]<.0008 and fresh["stamp"]>wrist)
                    metrics.update(frame=fresh["frame"],sha256=fresh["sha256"],current=verdict,stamp_ns=fresh["stamp"])
                arm.event("orchard_measured_residual",model=self.model,passed=bool(passed),**metrics)
                estimate = verdict
            arm.event("paper_bilateral_clearance_verified",passed=bool(passed),estimate=estimate,threshold_m=TOLERANCE_M)
            if not passed:
                raise RuntimeError("Observed stem does not fit the fixed bilateral centering clearance")

    return Refined


def freeze(previous, evidence, root):
    from .orchard_prospective_trials import METHODS, SCHEMA as PAIR_SCHEMA

    ref, observed = read(previous/"comparison.json"),read(evidence)
    require_hashes(ref["inputs"]|observed["inputs"])
    fixed = {r["tree"] for r in ref["rows"] if r["final_status"]=="scheduled"}
    both = {(r["tree"],r["method"]) for r in observed["runs"] if r["status"]=="tested" and not r["mobile"]["full_task"]}
    if ref["schema"]!=PAIR_SCHEMA or not fixed or both!={(n,m) for n in fixed for m in METHODS}:
        raise ValueError("The follow-up requires the six actual preserved first-stage outcomes")
    root.mkdir(exist_ok=False,parents=True)
    inputs = fingerprints([Path(__file__),previous/"comparison.json",evidence])
    new = root/"comparison.json"
    scope = ("Post-diagnostic repeat, not a new held-out cohort. Freeze both V35 policies, same route, target, "
             "geometry and native VLA. Earlier outcomes remain separate.")
    save(new,ref|dict(inputs=ref["inputs"]|inputs,measured_repair=SCHEMA,scope=scope))
    inputs |= fingerprints([new])
    for tree in sorted(fixed):
        for method in METHODS:
            stem = Path(f"tree_{tree:03d}")/method
            src,tgt = previous/stem,root/stem
            tgt.mkdir(parents=True)
            prior = read(src/"trial.json")
            require_hashes(prior["inputs"])
            cohort = tgt/"cohort.json"
            save(cohort,read(src/"cohort.json"))
            save(tgt/"trial.json",prior|dict(inputs=prior["inputs"]|inputs|fingerprints([src/"trial.json",cohort])))


def trial(root, tree, method, output):
    from . import mobile_optical_synchrony, orchard_deadline_harvest, orchard_prospective_trials, stem_transport_centered

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("Measured repair is for the local simulator only")
    manifest = read(root/"comparison.json")
    require_hashes(manifest["inputs"])
    if manifest.get("measured_repair")!=SCHEMA:
        raise ValueError("Missing signed measured-state protocol")
    sync, bridge = mobile_optical_synchrony.synchronized,orchard_deadline_harvest.bridge
    old = stem_transport_centered.CenteredRollout
    try:
        mobile_optical_synchrony.synchronized = lambda base:gated_capture(sync(base))
        orchard_deadline_harvest.bridge = lambda base,cfg:measured_advance(bridge,base,cfg)
        stem_transport_centered.CenteredRollout = bounded_refinement(old)
        orchard_prospective_trials.trial(root,tree,method,output)
    finally:
        mobile_optical_synchrony.synchronized = sync
        orchard_deadline_harvest.bridge = bridge
        stem_transport_centered.CenteredRollout = old


def batch(root):
    manifest = read(root/"comparison.json")
    require_hashes(manifest["inputs"])
    for r in manifest["rows"]:
        if r["final_status"]!="scheduled":
            continue
        tree = r["tree"]
        for method in r["order"]:
            folder = root/f"tree_{tree:03d}"/method/"runs"
            folder.mkdir()
            out = folder/f"tree_{tree:03d}_{WRIST_MODE}"
            cmd = [sys.executable,"-m",__spec__.name,"trial","--root",str(root),"--tree",str(tree),
                   "--method",method,"--output",str(out)]
            print(json.dumps(dict(tree=tree,method=method,stage="start")),flush=True)
            with out.with_suffix(".log").open("x",buffering=1) as fp:
                ret = subprocess.run(cmd,stdout=fp,stderr=subprocess.STDOUT,check=False).returncode
            save(out.with_suffix(".exit.json"),dict(argv=cmd,tree=tree,mode=WRIST_MODE,code=ret))
            print(json.dumps(dict(tree=tree,method=method,exit=ret)),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","trial"))
    for name in ("root","previous","evidence","output"):
        p.add_argument("--"+name,type=lambda s:Path(s).resolve(),required=name=="root")
    p.add_argument("--tree",type=int)
    p.add_argument("--method",choices=("learned","projected"))
    a = p.parse_args()
    if a.action=="freeze" and a.previous and a.evidence:
        freeze(a.previous,a.evidence,a.root)
    elif a.action=="batch":
        batch(a.root)
    elif a.action=="trial" and a.tree is not None and a.method and a.output:
        trial(a.root,a.tree,a.method,a.output)
    else:
        p.error("Supply the prior native outcomes or an isolated trial output")


if __name__=="__main__":
    main()
