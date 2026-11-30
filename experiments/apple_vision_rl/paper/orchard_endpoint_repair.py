"""Recertify a nearby measured switching endpoint without relaxing its gate."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_native_direction_pair import WRIST_MODE


SCHEMA = "measured-switch-endpoint-repair-v1"
FINAL_M = .0015
FINAL_RAD = .012
REPAIR_M = .006
REPAIR_RAD = .035
SETTLE_NS = 180_000_000
CASES = (
    ("straight_tree_002",2,"learned","",False),
    ("conditioned_tree_232",232,"projected","experimental_conditioned_live",True),
)


def within(errors, distance, angle):
    return len(errors)==2 and all(np.isfinite(errors)) and 0.<=errors[0]<=distance and 0.<=errors[1]<=angle


def endpoint_gate(base):
    from agribot_hil_apple.harvest import pose
    import rclpy

    from .contact_protocol import OPEN_M
    from .orchard_deadline_harvest import contact_budget, matching_state, plan_duration
    from .stem_match_plan import pose_gap

    class EndpointGate(base):
        _switch_cost = None

        def _check_budget(self,phase,remaining_s):
            result = super()._check_budget(phase,remaining_s)
            if phase=="switch":
                self._switch_cost = remaining_s
            return result

        def _move_checked(self,path,start,target,quat,park):
            if self._switch_cost is None:
                return super()._move_checked(path,start,target,quat,park)
            after_switch = self._switch_cost-plan_duration(path)
            self._switch_cost = None
            arm,checks = self.arm,self.paper_chain.checks
            measured = arm.state()
            goal = [*target,*quat]

            def jaw_valid():
                values = np.asarray(arm.opening())*OPEN_M
                return bool(np.isfinite(values).all() and np.max(abs(values-OPEN_M))<=.0004)

            def secured():
                return bool(self.phase=="pregrasp" and arm.parking_engaged and not self.recording and
                            self.close_stamp is None and not arm.report.get("held_fruit"))

            if not (secured() and matching_state(start,measured) and checks.valid(measured).valid and jaw_valid()):
                raise RuntimeError("Measured start does not match the collision-checked switching trajectory")
            arm.execute(path)
            first = self.current()
            observed = arm.wait_observation()["base_in_world"]
            body = pose_gap(park,observed)
            err = pose_gap(first,goal)
            details = dict(model=self.model,expected_tcp=goal,initial_tcp=first.tolist(),initial_error=list(err),
                           body_drift=list(body),downstream_s=after_switch)
            if within(err,FINAL_M,FINAL_RAD) and secured() and body[0]<=.004:
                arm.event("orchard_switch_endpoint",passed=True,repair="none",**details)
                return first,err[0]
            if not (secured() and jaw_valid() and within(body,.004,.015) and within(err,REPAIR_M,REPAIR_RAD)):
                arm.event("orchard_switch_endpoint",passed=False,repair="ineligible",**details)
                raise RuntimeError("Measured switch endpoint lies outside the bounded repair envelope")
            stamps = [a["stamp"] for a in self.anchors]
            now = arm.get_clock().now().nanoseconds
            if contact_budget(stamps,now,after_switch+SETTLE_NS*1e-9)["admitted"]:
                wall_end = time.monotonic()+.38
                while time.monotonic()<wall_end and arm.get_clock().now().nanoseconds-now<SETTLE_NS:
                    rclpy.spin_once(arm,timeout_sec=.015)
                stable = self.current()
                stable_err = pose_gap(stable,goal)
                new_body = pose_gap(park,arm.wait_observation()["base_in_world"])
                details.update(settled_error=list(stable_err),settled_body=list(new_body))
                if within(stable_err,FINAL_M,FINAL_RAD) and secured() and within(new_body,.004,.015):
                    self._check_budget("settled_switch",after_switch)
                    arm.event("orchard_switch_endpoint",passed=True,repair="settle_only",**details)
                    return stable,stable_err[0]
            current = self.current()
            state = arm.state()
            if not (secured() and jaw_valid() and within(pose_gap(current,goal),REPAIR_M,REPAIR_RAD) and
                    within(pose_gap(park,arm.wait_observation()["base_in_world"]),.004,.015) and checks.valid(state).valid):
                arm.event("orchard_switch_endpoint",passed=False,repair="lost_stationary_evidence",**details)
                raise RuntimeError("No bounded stationary certificate for the measured endpoint")
            refined = arm.cartesian(state,pose(target,quat))
            self._check_budget("endpoint_repair",plan_duration(refined)+after_switch)
            arm.event("orchard_switch_repair_command",model=self.model,measured_joints=list(state.joint_state.position),
                      before_tcp=current.tolist(),target=goal,tolerance=[FINAL_M,FINAL_RAD])
            try:
                result,error = super()._move_checked(refined,state,target,quat,park)
            except RuntimeError:
                arm.event("orchard_switch_endpoint",passed=False,repair="measured_cartesian",
                          final_error=list(pose_gap(self.current(),goal)),**details)
                raise
            arm.event("orchard_switch_endpoint",passed=True,repair="measured_cartesian",
                      final_error=list(pose_gap(result,goal)),**details)
            return result,error

    return EndpointGate


@contextmanager
def attach():
    from . import orchard_measured_repair

    previous = orchard_measured_repair.measured_advance
    orchard_measured_repair.measured_advance = lambda bridge,base,cfg:endpoint_gate(previous(bridge,base,cfg))
    try:
        yield
    finally:
        orchard_measured_repair.measured_advance = previous


def freeze(previous, root):
    root.mkdir(exist_ok=False,parents=True)
    for label,tree,method,sub,conditioned in CASES:
        source = previous/sub
        model = source/"comparison.json"
        baseline = source/"verified_pairs.json"
        cfg,old = read(model),read(baseline)
        require_hashes(cfg["inputs"]|old["inputs"])
        source_row, = (r for r in old["runs"] if r["tree"]==tree and r["method"]==method)
        if source_row["mobile"]["full_task"] or source_row["mobile"]["error"]!="Prepared motion did not reach its checked parked pose":
            raise ValueError("Need the original unmodified endpoint failure for each diagnostic")
        row, = (r for r in cfg["rows"] if r["tree"]==tree and r["final_status"]=="scheduled")
        slug = Path(f"tree_{tree:03d}")/method
        old_dir = source/slug
        branch = root/label
        target = branch/slug
        target.mkdir(parents=True)
        case = read(old_dir/"trial.json")
        require_hashes(case["inputs"])
        signed = fingerprints([Path(__file__),model,baseline,old_dir/"trial.json"])
        comparison = branch/"comparison.json"
        save(comparison,cfg|dict(inputs=cfg["inputs"]|signed,rows=[row|dict(order=[method])],endpoint_schema=SCHEMA,
             endpoint_case=dict(tree=tree,method=method,conditioned=conditioned),
             scope="Same-tree diagnosis. Only one measured endpoint repair is allowed; original final pose gates retained."))
        cohort = target/"cohort.json"
        save(cohort,read(old_dir/"cohort.json"))
        save(target/"trial.json",case|dict(inputs=case["inputs"]|signed|fingerprints([comparison,cohort])))


def trial(root, output):
    from . import orchard_measured_repair, orchard_terminal_live_trial

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("Endpoint experiment is restricted to localhost Gazebo")
    cfg = read(root/"comparison.json")
    require_hashes(cfg["inputs"])
    if cfg["endpoint_schema"]!=SCHEMA:
        raise ValueError("Unknown endpoint study")
    case = cfg["endpoint_case"]
    with attach():
        if case["conditioned"]:
            orchard_terminal_live_trial.trial(root,output)
        else:
            orchard_measured_repair.trial(root,case["tree"],case["method"],output)


def batch(root):
    for label,tree,method,_,_ in CASES:
        folder = root/label
        tag = f"tree_{tree:03d}"
        parent = folder/tag/method/"runs"
        parent.mkdir()
        out = parent/f"{tag}_{WRIST_MODE}"
        cmd = [sys.executable,"-m",__spec__.name,"trial","--root",str(folder),"--output",str(out)]
        with out.with_suffix(".log").open("x",buffering=1) as fp:
            code = subprocess.run(cmd,stdout=fp,stderr=subprocess.STDOUT,check=False).returncode
        save(out.with_suffix(".exit.json"),dict(argv=cmd,tree=tree,mode=WRIST_MODE,code=code))
        print(json.dumps(dict(label=label,exit=code,run=str(out))),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","trial"))
    for a in ("root","previous","output"):
        p.add_argument("--"+a,type=lambda s:Path(s).resolve(),required=a=="root")
    v = p.parse_args()
    if v.action=="freeze" and v.previous:
        freeze(v.previous,v.root)
    elif v.action=="batch":
        batch(v.root)
    elif v.action=="trial" and v.output:
        trial(v.root,v.output)
    else:
        p.error("Supply the signed prior failures or run output")


if __name__=="__main__":
    main()
