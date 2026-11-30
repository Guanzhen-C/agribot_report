"""Exercise the measured endpoint recovery with a real, isolated wrist backoff."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_native_direction_pair import WRIST_MODE


BACKOFF_M = .0032
EXTRA_REPAIR_RESERVE_S = .78
SCHEMA = "native-endpoint-backoff-challenge-v1"


def challenge(base):
    from agribot_hil_apple.harvest import pose
    from scipy.spatial.transform import Rotation

    from .orchard_deadline_harvest import contact_budget, plan_duration
    from .orchard_endpoint_repair import FINAL_M, FINAL_RAD, within
    from .stem_match_plan import pose_gap

    class Backoff(base):
        _pending_cost = None

        def _check_budget(self,phase,remaining_s):
            result = super()._check_budget(phase,remaining_s)
            if phase=="switch":
                self._pending_cost = remaining_s
            return result

        def _move_checked(self,path,start,target,quat,park):
            if self._pending_cost is None:
                return super()._move_checked(path,start,target,quat,park)
            tail = self._pending_cost-plan_duration(path)
            self._pending_cost = None
            arm = self.arm
            execute = arm.execute

            def with_backoff(trajectory):
                execute(trajectory)
                if trajectory is not path:
                    return
                original = self.current()
                errors = pose_gap(original,[*target,*quat])
                body = pose_gap(arm.wait_observation()["base_in_world"],park)
                if not (arm.parking_engaged and within(errors,FINAL_M,FINAL_RAD) and within(body,.004,.015)):
                    raise RuntimeError("Challenge requires a valid original switch before the deliberate perturbation")
                rotation = Rotation.from_quat(quat)
                goal = original[:3]+rotation.apply([0.,0.,-BACKOFF_M])
                measured = arm.state()
                if not self.paper_chain.checks.valid(measured).valid:
                    raise RuntimeError("The deliberate backoff has no collision-free start")
                offset = arm.cartesian(measured,pose(goal,quat))
                stamps = [r["stamp"] for r in self.anchors]
                slack = contact_budget(stamps,arm.get_clock().now().nanoseconds,
                                       tail+plan_duration(offset)+EXTRA_REPAIR_RESERVE_S)
                arm.event("orchard_endpoint_challenge_budget",**slack)
                if not slack["admitted"]:
                    raise RuntimeError("Insufficient time for the deliberate shift and actual measured recovery")
                execute(offset)
                end = self.current()
                delta = rotation.inv().apply(end[:3]-original[:3])
                arm.event("orchard_endpoint_backoff_injected",requested_m=BACKOFF_M,actual_local_m=delta.tolist(),
                          old_pose=original.tolist(),new_pose=end.tolist(),label="isolated physical wrist experiment")
                if abs(delta[2]+BACKOFF_M)>.0007 or abs(delta[0])>.0008 or abs(delta[1])>.0008:
                    raise RuntimeError("The actual injected displacement was not the declared controlled action")

            arm.execute = with_backoff
            try:
                return super()._move_checked(path,start,target,quat,park)
            finally:
                arm.execute = execute

    return Backoff


def freeze(source, root):
    cfg, provenance = read(source/"comparison.json"),read(source/"verified_pairs.json")
    require_hashes(cfg["inputs"]|provenance["inputs"])
    accepted = [r for r in provenance["runs"] if r["method"]=="learned" and r["mobile"]["full_task"]]
    tree = min(r["tree"] for r in accepted)
    row, = [r for r in cfg["rows"] if r["tree"]==tree and r["final_status"]=="scheduled"]
    method = "learned"
    old = source/f"tree_{tree:03d}"/method
    case = read(old/"trial.json")
    require_hashes(case["inputs"])
    root.mkdir(exist_ok=False,parents=True)
    folder = root/f"tree_{tree:03d}"/method
    folder.mkdir(parents=True)
    signed = fingerprints([Path(__file__),source/"comparison.json",source/"verified_pairs.json",old/"trial.json"])
    p = root/"comparison.json"
    save(p,cfg|dict(inputs=cfg["inputs"]|signed,rows=[row|dict(order=[method])],challenge=SCHEMA,
                   scope="Deliberate and measured 3.2 mm software-simulator wrist backoff on a previously passed site. "
                         "No unlabelled natural or prospective outcome."))
    co = folder/"cohort.json"
    save(co,read(old/"cohort.json"))
    save(folder/"trial.json",case|dict(inputs=case["inputs"]|signed|fingerprints([p,co])))


def trial(root, output):
    from . import orchard_endpoint_repair,orchard_measured_repair

    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("96","1"):
        raise RuntimeError("Actuator challenge is local simulation only")
    cfg = read(root/"comparison.json")
    require_hashes(cfg["inputs"])
    if cfg.get("challenge")!=SCHEMA:
        raise ValueError("Unknown local actuator challenge")
    row, = cfg["rows"]
    with orchard_endpoint_repair.attach():
        old = orchard_measured_repair.measured_advance
        try:
            orchard_measured_repair.measured_advance = lambda bridge,base,settings:challenge(old(bridge,base,settings))
            orchard_measured_repair.trial(root,row["tree"],"learned",output)
        finally:
            orchard_measured_repair.measured_advance = old


def batch(root):
    cfg = read(root/"comparison.json")
    row, = cfg["rows"]
    tree = row["tree"]
    slug = f"tree_{tree:03d}"
    folder = root/slug/"learned/runs"
    folder.mkdir()
    run = folder/f"{slug}_{WRIST_MODE}"
    av = [sys.executable,"-m",__spec__.name,"trial","--root",str(root),"--output",str(run)]
    with run.with_suffix(".log").open("x",buffering=1) as fp:
        code = subprocess.run(av,stdout=fp,stderr=subprocess.STDOUT,check=False).returncode
    save(run.with_suffix(".exit.json"),dict(argv=av,tree=tree,mode=WRIST_MODE,code=code))
    print(json.dumps(dict(tree=tree,code=code)),flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","trial"))
    for k in ("root","source","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    a = p.parse_args()
    if a.action=="freeze" and a.source:
        freeze(a.source,a.root)
    elif a.action=="batch":
        batch(a.root)
    elif a.action=="trial" and a.output:
        trial(a.root,a.output)
    else:
        p.error("Supply native success evidence and isolated output")


if __name__=="__main__":
    main()
