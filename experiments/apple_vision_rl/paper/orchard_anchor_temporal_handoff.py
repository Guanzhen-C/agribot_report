"""Require fresh same-pose agreement before the handoff to active stem views."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from . import orchard_anchor_measured_handoff as measured
from .approach_capture import fingerprints, require_hashes
from .collect import simulation_slot
from .joint_stations import read, save
from .stem_match_plan import comparable


REVISION = "same-pose-raw-vla-advance-consensus-v72"
MAX_OBSERVATIONS = 3
SPACING_NS = 60_000_000
SIM_BUDGET_NS = 1_500_000_000
WALL_BUDGET_NS = 4_000_000_000


class AdvanceConsensus:
    def __init__(self, minimum_margin):
        if not math.isfinite(minimum_margin) or minimum_margin <= 0:
            raise ValueError("Invalid native VLA margin")
        self.minimum_margin = minimum_margin
        self.records = []

    def add(self, sample, action, evidence):
        if len(self.records) >= MAX_OBSERVATIONS:
            raise RuntimeError("The same-pose VLA observation budget is exhausted")
        stamps, tcp, body, joints = sample
        margin = evidence["margin"]
        if (len(stamps)!=2 or min(stamps)<=0 or len(tcp)!=7 or len(body)!=7 or len(joints)!=8 or
                not np.isfinite([*tcp,*body,*joints,margin]).all()):
            raise ValueError("Invalid measured pregrasp evidence")
        if self.records:
            first, last = self.records[0], self.records[-1]
            diff = np.abs(np.asarray(joints)-first["joints"])
            if (any(t-s<SPACING_NS for t,s in zip(stamps,last["stamps"],strict=True)) or
                    max(t-s for t,s in zip(stamps,first["stamps"],strict=True))>SIM_BUDGET_NS or
                    not comparable(tcp,body,first["tcp"],first["base"]) or
                    np.max(diff[:6])>.003 or np.max(diff[6:])>.0004):
                raise RuntimeError("The pregrasp images did not come from the same settled open pose")
        usable = bool(action=="ADVANCE" and evidence["accepted"] and margin>=self.minimum_margin)
        confirmed = bool(self.records and self.records[-1]["usable"] and usable)
        self.records.append(dict(stamps=list(stamps),tcp=list(tcp),base=list(body),joints=list(joints),
                                raw_action=action,margin=float(margin),usable=usable,confirmed=confirmed,
                                model_input=evidence["model_input"],scores=evidence["scores"]))
        return confirmed


def sample_file(path):
    with np.load(path,allow_pickle=False) as f:
        wrist,depth,overview = (int(f[n]) for n in ("wrist_rgb_stamp_ns","depth_stamp_ns","overview_stamp_ns"))
        if abs(wrist-depth)>65_000_000 or abs(overview-depth)>160_000_000:
            raise RuntimeError("Pregrasp consensus requires synchronized original images")
        return (depth,overview),f["tcp_in_base"].tolist(),f["base_in_world"].tolist(),f["joint_positions"].tolist()


def guard_actor(original, cfg, role, out, optical):
    from task_vla_wire import Action

    class ConsensusRoute(original(cfg,role,out,optical)):
        def request_action(self, step, images, state, suffix=""):
            action,evidence = super().request_action(step,images,state,suffix)
            if self.recording or self.phase!="pregrasp" or action!=Action.ADVANCE or suffix:
                return action,evidence

            clock = self.arm.get_clock()
            deadline = time.monotonic_ns()+WALL_BUDGET_NS
            decision = AdvanceConsensus(self.arm.policy.metadata["min_margin"])
            tail = ""
            for attempt in range(MAX_OBSERVATIONS):
                raw = self.directory/"raw"/f"step_{step:02d}{tail}.npz"
                sample = sample_file(raw)
                if time.monotonic_ns()>deadline or clock.now().nanoseconds-sample[0][0]>SIM_BUDGET_NS:
                    raise RuntimeError("The unchanged pregrasp decision received stale evidence")
                confirmed = decision.add(sample,action.name,evidence)
                self.arm.event("pregrasp_advance_consensus",step=step,attempt=attempt,raw_frame=str(raw),
                               min_margin=decision.minimum_margin,**decision.records[-1])
                if confirmed:
                    return action,dict(evidence,consensus="two_consecutive_raw_advance_votes",
                                       decision_wrist_stamp_ns=sample[0][0],decision_overview_stamp_ns=sample[0][1])
                if attempt+1==MAX_OBSERVATIONS:
                    break
                tail = f"_advance_consensus_{attempt+1}"
                bound = tuple(v+SPACING_NS-1 for v in sample[0])
                images,state,*_ = self.observe(step,tail,after=bound)
                action,evidence = super().request_action(step,images,state,tail)
            raise RuntimeError("Two unmodified ADVANCE votes were not supported at the measured pregrasp pose")

    return ConsensusRoute


def freeze(previous, root):
    prev = previous/"protocol.json"
    cfg = read(prev)
    if cfg.get("motion_revision")!=measured.REVISION or cfg.get("perception_revision"):
        raise ValueError("Start from the original measured-state handoff")
    history = [previous/role/"harvest.json" for role in cfg["roles"]]
    paths = [prev,Path(__file__),*history,Path(__file__).parent.parent/"task_vla_rollout.py"]
    signed = cfg["inputs"]|fingerprints(paths)
    require_hashes(signed)
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",cfg|dict(inputs=signed,perception_revision=REVISION,
         consensus=dict(samples=MAX_OBSERVATIONS,min_spacing_ns=SPACING_NS,sim_budget_ns=SIM_BUDGET_NS,
                        wall_budget_ns=WALL_BUDGET_NS,scoring="unchanged native margin; two consecutive raw ADVANCE"),
         measurement_source=str(previous)))


def worker(root, role, out):
    cfg=read(root/"protocol.json")
    if cfg.get("perception_revision")!=REVISION:
        raise ValueError("Expected the registered temporal handoff")
    original = measured.actor_class
    measured.actor_class = lambda *args:guard_actor(original,*args)
    try:
        measured.worker(root,role,out)
    finally:
        measured.actor_class = original


def batch(root):
    measured.isolated()
    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    with simulation_slot():
        for role in cfg["roles"]:
            out = root/role
            args = [sys.executable,"-m",__spec__.name,"worker","--root",str(root),"--role",role,"--output",str(out)]
            with out.with_suffix(".log").open("x") as log:
                result = subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=False,
                                        env=dict(os.environ,ROS_LOG_DIR=str(root/"ros")))
            save(out.with_suffix(".json"),dict(role=role,argv=args,process_exit=result.returncode))
            print(json.dumps(dict(role=role,exit=result.returncode)),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","batch","worker"))
    for key in ("root","previous","output"):
        parser.add_argument("--"+key,required=key=="root",type=lambda s:Path(s).resolve())
    parser.add_argument("--role",choices=measured.ROLES)
    args = parser.parse_args()
    if args.command=="freeze":
        freeze(args.previous,args.root)
    elif args.command=="batch":
        batch(args.root)
    else:
        worker(args.root,args.role,args.output)
