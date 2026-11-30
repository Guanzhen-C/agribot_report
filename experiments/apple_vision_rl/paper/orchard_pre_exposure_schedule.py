"""Admit the entire checked action sequence before starting the landmark clock."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_deadline_harvest import (CAMERA_S, DISPLACEMENT_S, MAX_AGE_NS, TERMINAL_S,
                                      contact_budget, matching_state, plan_duration)
from .orchard_native_direction_pair import WRIST_MODE


SCHEMA = "collision-and-clock-screened-pre-exposure-schedule-v1"
METHOD = "learned"
PREVIEW_MARGIN_S = .16
ROLES = ("scheduled","top_score")
ROUNDS = (ROLES,ROLES[::-1])


def remaining(second_motion, switch, advance):
    values = second_motion,switch,advance
    if not all(math.isfinite(t) and t>=0. for t in values):
        raise ValueError("A schedule needs finite nonnegative motion durations")
    return math.fsum((*values,CAMERA_S,DISPLACEMENT_S,TERMINAL_S))


def screened_choice(rows):
    feasible = [r for r in rows if r.get("certified") and math.isfinite(r["score"]) and
                math.ceil((r["remaining_s"]+PREVIEW_MARGIN_S)*1e9)<=MAX_AGE_NS]
    return max(feasible,key=lambda q:(q["score"],-q["remaining_s"],-q["index"],q["kind"]=="continue"),default=None)


@dataclass(frozen=True)
class Motion:
    receipt: dict
    proof: dict
    angle: Any
    direction: Any
    pre: Any
    axis: Any
    quat: Any
    switch: Any
    staged: Any
    advance: Any
    terminal: Any


def plans(owner, second_start, second_motion, park, candidates):
    from agribot_hil_apple.harvest import pose
    from parked_scene import VIEW_DISTANCE

    from .anchored_reach import transport_angle
    from .chain_oracle import NoPlan, finish_state
    from .stem_match_plan import pose_gap

    arm,checks = owner.arm,owner.paper_chain.checks
    checks.inspect_start(second_start)
    receipts, planned = [],[]
    for entry in candidates:
        index, direction = entry["index"],entry["world_direction"]
        general = dict(index=index,score=entry["learned_score"],direction=direction)
        angle = transport_angle(direction,park,checks.grasp,checks.shoulder,checks.stem)
        proof = checks.check(*angle)
        if proof["labels"]!=[1]*4 or checks.last_staging is None:
            receipts.append(general|dict(kind="switch",certified=False,labels=proof["labels"],reason=proof["details"]))
            continue
        switch,pre,axis,quat = checks.last_staging
        staged = finish_state(switch,second_start)
        term = pre+VIEW_DISTANCE*axis
        variants = [("switch",switch,staged)]
        delta,angle_diff = pose_gap([*pre,*quat],[*owner.target,*owner.q])
        # On the same canonical ray, a forward Cartesian continuation need not backtrack to pregrasp.
        if delta<=.0015 and angle_diff<=.012:
            variants.append(("continue",None,second_start))
        for kind,first,initial in variants:
            r = general|dict(kind=kind,labels=proof["labels"])
            receipts.append(r)
            try:
                advance = arm.cartesian(initial,pose(term,quat))
                final = finish_state(advance,initial)
                if kind=="continue":
                    extra = checks.check_current_grasp(final)
                    r["continue_labels"] = extra["labels"]
                    if extra["labels"]!=[1]*4:
                        raise NoPlan("Loaded transfer not certified from the continued terminal state")
                stages = [plan_duration(path) if path is not None else 0. for path in (first,advance)]
                left = remaining(second_motion,*stages)
            except (NoPlan,RuntimeError,ValueError) as e:
                r.update(certified=False,reason=str(e))
                continue
            r.update(certified=True,switch_s=stages[0],advance_s=stages[1],remaining_s=left,headroom_s=MAX_AGE_NS*1e-9-left)
            planned.append(Motion(r,proof,angle,direction,pre,axis,quat,first,initial,advance,term))
    chosen = screened_choice(receipts)
    actual = next((p for p in planned if p.receipt is chosen),None)
    return receipts,actual


def bridge_with_preview(original,base,config):
    from agribot_hil_apple.harvest import pose
    from scipy.spatial.transform import Rotation

    from .adaptive_stem_views import MIN_PAIR_M
    from .chain_oracle import finish_state
    from .orchard_canonical_anchor import FRESH_STROKES
    from .stem_match_plan import pose_gap
    from .stem_transport_data import FULL_M, progress

    class Scheduler(original(base,config)):
        def sniff(self):
            arm = self.arm
            advance = unique(arm.report["events"],"task_policy_step",action="ADVANCE",accepted=True)
            selection = unique(arm.report["events"],"online_terminal_forecast_choice")
            if (not advance or not selection or advance["guard_state"]!="pregrasp" or
                    advance["model"]!=self.model or selection["model"]!=self.model or
                    selection["step"]!=advance["step"] or self.phase!="pregrasp" or
                    self.close_stamp is not None or self.recording or
                    not arm.parking_engaged or arm.report.get("held_fruit")):
                raise RuntimeError("Only an actually accepted VLA advance may schedule landmark acquisition")
            first = self.frame(self.approach_frame)
            park = arm.wait_observation()["base_in_world"]
            mid = self.target+.026*np.asarray(self.direction)
            if (pose_gap(self.current(),[*mid,*self.q])[0]>.0025 or
                    pose_gap(first["base"],park)[0]>.004 or pose_gap(self.current(),first["tcp"])[0]>.001):
                raise RuntimeError("The forecast frame must match the actual canonical midpoint")
            initial = arm.state()
            probes,start = [],initial
            for delta in FRESH_STROKES:
                aim = self.target+delta*np.asarray(self.direction)
                command = arm.cartesian(start,pose(aim,self.q))
                probes.append((command,start,aim,delta))
                start = finish_state(command,start)
            candidates = [r for r in selection["measurements"] if r.get("complete") and "learned_score" in r]
            if len(candidates)<2:
                raise RuntimeError("No comparable live certified directions")
            second_s = plan_duration(probes[1][0])
            offered,chosen = plans(self,start,second_s,park,candidates)
            tick = arm.get_clock().now().nanoseconds
            if (not matching_state(initial,arm.state()) or pose_gap(first["tcp"],self.current())[0]>.001 or
                    pose_gap(park,arm.wait_observation()["base_in_world"])[0]>.004 or not arm.parking_engaged):
                raise RuntimeError("Pre-exposure planning did not start from an unchanged stationary arm")
            arm.event("orchard_pre_exposure_schedule",time_ns=tick,model=self.model,
                      max_age_ns=MAX_AGE_NS,preview_margin_s=PREVIEW_MARGIN_S,source_choice=selection["choice"],
                      provisional_second_s=second_s,forecasts=offered,chosen=chosen.receipt if chosen else None)
            if chosen is None:
                raise RuntimeError("No exact direction sequence fits the original contact horizon before taking a fresh image")
            switch_s,advance_s = (chosen.receipt[k] for k in ("switch_s","advance_s"))
            arm.event("advance_direction_rechecked",model=self.model,angle=chosen.angle,direction=chosen.direction,
                      proof=chosen.proof,prior_frame=first["path"],prior_stamp_ns=first["stamp"],vla_step=advance["step"],
                      start_joints=list(start.joint_state.position),timing="before either fresh landmark exposure")
            arm.event("orchard_contact_plan_ready",model=self.model,switch_s=switch_s,advance_s=advance_s,
                      minimum_observation_spacing_m=MIN_PAIR_M)
            anchors=[]
            for i,(path,state,target,delta) in enumerate(probes):
                if i:
                    row=contact_budget([anchors[0]["stamp"]],arm.get_clock().now().nanoseconds,chosen.receipt["remaining_s"])
                    arm.event("orchard_second_view_budget",first_anchor_ns=anchors[0]["stamp"],
                              available_s=row["available_s"],remaining_work_s=row["remaining_work_s"],
                              admitted=row["admitted"])
                    if not row["admitted"]:
                        raise RuntimeError("Actual first observation cannot survive the remaining checked sequence")
                self._move_checked(path,state,target,self.q,park)
                step,_,wrist,overview=self.approach_frame
                self.observe(step,f"_deadline_canonical_{i}",after=(wrist,overview))
                seen=self.frame(self.approach_frame)
                if (pose_gap(seen["tcp"],[*target,*self.q])[0]>.0015 or pose_gap(seen["base"],park)[0]>.004 or
                        abs(progress(first,seen)-(delta-.026))>.0025):
                    raise RuntimeError("A fresh landmark was not collected at the verified camera stroke")
                found=self.anchor(seen,FULL_M-delta)
                if found is None:
                    raise RuntimeError("Fresh depth did not support an independent canonical stem axis")
                anchors.append(found)
            a,b=anchors
            separation=pose_gap(a["tcp"],b["tcp"])[0]
            if separation<MIN_PAIR_M or a["stamp"]>=b["stamp"]:
                raise RuntimeError("Canonical evidence still requires two fresh independent observations")
            self.anchors=anchors
            arm.event("paper_stem_temporal_anchors",mode=self.stem_mode,advance_m=separation,
                      original_frame=a["path"],middle_frame=b["path"],anchors=anchors,
                      scope="Real parked observations; winning sequence registered before the first exposure")
            if chosen.switch is not None:
                self._check_budget("switch",switch_s+advance_s+DISPLACEMENT_S+TERMINAL_S)
                actual,error=self._move_checked(chosen.switch,start,chosen.pre,chosen.quat,park)
                arm.event("advance_direction_executed",model=self.model,vla_step=advance["step"],from_tcp=b["tcp"],
                          actual_tcp=actual.tolist(),motion_error_m=error,endpoint_source="live settled FK")
            self._check_budget("advance",advance_s+DISPLACEMENT_S+TERMINAL_S)
            actual,error=self._move_checked(chosen.advance,chosen.staged,chosen.terminal,chosen.quat,park)
            arm.event("orchard_scheduled_advance_executed",index=chosen.receipt["index"],kind=chosen.receipt["kind"],
                      actual_tcp=actual.tolist(),endpoint_error_m=error,anchor_stamps_ns=[a["stamp"],b["stamp"]])
            self.target,self.direction,self.q=chosen.pre,chosen.axis,chosen.quat
            self.lateral=Rotation.from_quat(chosen.quat).apply([0.,1.,0.])

    return Scheduler


@contextmanager
def install():
    from . import orchard_deadline_harvest

    old=orchard_deadline_harvest.bridge
    orchard_deadline_harvest.bridge=lambda base,config:bridge_with_preview(old,base,config)
    try:
        yield
    finally:
        orchard_deadline_harvest.bridge=old


def freeze(previous,root):
    protocol,verified=previous/"protocol.json",previous/"verified_parked.json"
    p,v=map(read,(protocol,verified))
    require_hashes(p["inputs"]|v["inputs"])
    source,=[row for row in v["rows"] if row["variant"]=="aim_only"]
    if not source["aim_used"] or not source["verified_wrist"] or source["full_parked_task"]:
        raise ValueError("This comparison must reuse the native post-reacquisition time veto")
    trace=Path(source["directory"])/"harvest.json"
    prior=unique(read(trace)["events"],"orchard_second_view_budget")
    if prior is None or prior["admitted"]:
        raise ValueError("The archived baseline did not have the specified budget failure")
    tree=p["tree"]
    tag=Path(f"tree_{tree:03d}")/METHOD
    points=[protocol,verified,trace,previous/"measured_spawn.json",Path(__file__)]
    source_root=previous/"aim_only"
    branch_source=source_root/"comparison.json"
    trial_source=source_root/tag/"trial.json"
    cohort=source_root/tag/"cohort.json"
    old,t,c=map(read,(branch_source,trial_source,cohort))
    signed=p["inputs"]|v["inputs"]|old["inputs"]|t["inputs"]|fingerprints([*points,branch_source,trial_source,cohort])
    require_hashes(signed)
    root.mkdir(exist_ok=False,parents=True)
    scope="Same-tree stationary paired diagnostic. Only the pre-exposure sequence scheduler may vary."
    runs=[]
    for i,order in enumerate(ROUNDS):
        for role in order:
            branch=root/f"r{i:02d}_{role}"/"aim_only"
            home=branch/tag
            home.mkdir(parents=True)
            dest=branch/"comparison.json"
            save(dest,old|dict(inputs=signed,pre_exposure_schema=SCHEMA,schedule_role=role,scope=scope))
            save(home/"cohort.json",c)
            save(home/"trial.json",t|dict(inputs=signed|fingerprints([dest,home/"cohort.json"]),scope=scope))
            runs.append(dict(round=i,role=role,branch=str(branch),inputs=fingerprints([dest,home/"trial.json"])))
    save(root/"protocol.json",dict(schema=SCHEMA,tree=tree,archive=p["archive"],runs=runs,inputs=signed,
         archived_budget=prior,preview_margin_s=PREVIEW_MARGIN_S,scope=scope))


def run(branch,output):
    from .orchard_wrist_reacquisition import run as target

    cfg=read(branch/"comparison.json")
    require_hashes(cfg["inputs"])
    if cfg["pre_exposure_schema"]!=SCHEMA or cfg["schedule_role"] not in ROLES:
        raise ValueError("This program only runs the frozen local schedule comparison")
    if cfg["schedule_role"]=="scheduled":
        with install():
            target(branch,output)
    else:
        target(branch,output)


def batch(root,round_id):
    p=read(root/"protocol.json")
    require_hashes(p["inputs"])
    tree=p["tree"]
    for job in p["runs"]:
        if job["round"]!=round_id:
            continue
        require_hashes(job["inputs"])
        branch=Path(job["branch"])
        home=branch/f"tree_{tree:03d}"/METHOD/"runs"
        home.mkdir()
        out=home/f"tree_{tree:03d}_{WRIST_MODE}"
        cmd=[sys.executable,"-m",__spec__.name,"run","--root",str(branch),"--output",str(out)]
        print(json.dumps(dict(round=round_id,role=job["role"],stage="start")),flush=True)
        with out.with_suffix(".log").open("x",buffering=1) as log:
            rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=False).returncode
        save(out.with_suffix(".exit.json"),dict(argv=cmd,tree=tree,mode=WRIST_MODE,code=rc))
        print(json.dumps(dict(round=round_id,role=job["role"],exit=rc)),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("freeze","batch","run"))
    for name in ("root","previous","output"):
        parser.add_argument("--"+name,type=lambda x:Path(x).resolve(),required=name=="root")
    parser.add_argument("--round",type=int,choices=range(len(ROUNDS)))
    args=parser.parse_args()
    if args.action=="freeze" and args.previous:
        freeze(args.previous,args.root)
    elif args.action=="batch" and args.round is not None:
        batch(args.root,args.round)
    elif args.action=="run" and args.output:
        run(args.root,args.output)
    else:
        parser.error("Specify frozen source, paired round, or isolated output")
