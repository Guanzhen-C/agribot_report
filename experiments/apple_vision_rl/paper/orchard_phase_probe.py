"""Collect comparable VLA votes after waiting or a checked pregrasp wrist retreat."""

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_factorized_schedule import SCHEMA as FACTOR_SCHEMA, installed, join_clock
from .orchard_pre_exposure_schedule import METHOD, WRIST_MODE


SCHEMA = "measured-pregrasp-parallax-vote-v1"
ROLES = ("passive", "axial")
RETRACTION_M = .018
MAX_SIM_NS = 8_000_000_000
MAX_WALL_NS = 12_000_000_000
MIN_SPACING_NS = 60_000_000


def agree(votes, margin):
    if len(votes)!=2 or not math.isfinite(margin) or margin<=0:
        return False
    a,b=votes
    return bool(all(v["action"]=="ADVANCE" and v["accepted"] and v["margin"]>=margin for v in votes) and
                b["wrist_ns"]-a["wrist_ns"]>=MIN_SPACING_NS and b["overview_ns"]-a["overview_ns"]>=MIN_SPACING_NS and
                a["wrist_ns"]>0 and a["overview_ns"]>0 and math.dist(a["tcp"][:3],b["tcp"][:3])<=.0015)


def freeze(source,root):
    doc=source/"audited/verified.json"
    result=read(doc)
    require_hashes(result["inputs"])
    rows=result["rows"]
    if len(rows)!=2 or any(not r["stages"]["target"] or r["stages"]["planned"] for r in rows):
        raise ValueError("The diagnostic starts from a preserved pregrasp-only failure on both native branches")
    tested={}
    for r in rows:
        h=Path(r["run"])/"harvest.json"
        e=unique(read(h)["events"],"task_policy_step",guard_state="pregrasp")
        if not e or e["accepted"] or e["action"]!="RIGHT":
            raise ValueError("The source must have independent low-margin pregrasp decisions")
        tested |= fingerprints([h,Path(r["run"])/e["model_input"]])
    ref,=[r for r in rows if r["role"]=="combined"]
    tree,park,site=ref["tree"],ref["park"],ref["site"]
    base=source/ref["case"]/"combined/fresh_front"
    key=Path(f"tree_{tree:03d}")/METHOD
    files=(base/"comparison.json",base/key/"cohort.json",base/key/"trial.json")
    cfg,cohort,trial=map(read,files)
    signature=result["inputs"]|cfg["inputs"]|trial["inputs"]|tested|fingerprints([*files,doc,Path(__file__)])
    require_hashes(signature)
    root.mkdir(exist_ok=False,parents=True)
    jobs=[]
    scope="Post-diagnostic same-fruit, same-park paired capture; do not use as independent transfer or fitting data."
    for role in ROLES:
        branch=root/role/"fresh_front"
        part=branch/key
        part.mkdir(parents=True)
        c,h,t=branch/"comparison.json",part/"cohort.json",part/"trial.json"
        save(c,cfg|dict(inputs=signature,reobserve_schema=SCHEMA,reobserve_role=role,scope=scope))
        save(h,cohort)
        save(t,trial|dict(inputs=signature|fingerprints([c,h])))
        jobs.append(dict(tree=tree,park=park,site=site,independent=False,case=role,role="combined",
                         branch=str(branch),inputs=fingerprints([c,h,t])))
    save(root/"protocol.json",dict(schema=FACTOR_SCHEMA,probe_schema=SCHEMA,inputs=signature,runs=jobs,
         retreat_m=RETRACTION_M,max_sim_ns=MAX_SIM_NS,min_spacing_ns=MIN_SPACING_NS,scope=scope))
    print(json.dumps(dict(tree=tree,park=park,roles=ROLES)),flush=True)


def wrap(original,base,cfg,role):
    from agribot_hil_apple.harvest import pose
    from rclpy import spin_once
    from task_vla_wire import Action

    from .chain_oracle import finish_state
    from .orchard_deadline_harvest import matching_state, plan_duration
    from .stem_match_plan import pose_gap

    class PhaseProbe(original(base,cfg)):
        def phase_time(self,reserve_ns=0):
            arm=self.arm
            now=arm.get_clock().now().nanoseconds
            if (not arm.parking_engaged or self.phase!="pregrasp" or self.close_stamp is not None or
                    now<self.phase_start_ns or now+reserve_ns-self.phase_start_ns>MAX_SIM_NS or
                    time.monotonic_ns()-self.phase_wall_ns>MAX_WALL_NS):
                raise RuntimeError("The bounded parked observation retry is no longer valid")
            return now

        def phase_vote(self,step,suffix,sample,label,extra=False):
            img,state,wrist,overview,*_=sample
            arm=self.arm
            action,e=super().request_action(step,img,state,suffix+"_phase_vote")
            f=self.frame((step,suffix,wrist,overview))
            report=dict(label=label,method=role,step=step,action=action.name,margin=e["margin"],accepted=e["accepted"],
                        scores=e["scores"],wrist_ns=wrist,overview_ns=overview,tcp=f["tcp"],body=f["base"],
                        files=fingerprints([Path(f["path"]),arm.output_dir/e["model_input"]]),
                        raw=f["path"],encoded=str(arm.output_dir/e["model_input"]))
            if extra:
                now=join_clock(wrist,lambda:arm.get_clock().now().nanoseconds,lambda:spin_once(arm,timeout_sec=.008))
                report["clock"]=now
                arm.event("orchard_pregrasp_vote",**report)
                if not now["accepted"] or pose_gap(self.phase_body,f["base"])[0]>.004 or pose_gap(self.phase_body,f["base"])[1]>.015:
                    raise RuntimeError("New view lacks the original parked condition or real exposure clock")
                self.phase_time()
            else:
                arm.event("orchard_pregrasp_vote",**report)
            return action,e,report

        def phase_move(self,path,start,target,phase):
            arm=self.arm
            checks=self.paper_chain.checks
            start_ns=self.phase_time(math.ceil(plan_duration(path)*1e9))
            q=arm.state()
            if not matching_state(start,q) or not checks.valid(q).valid:
                raise RuntimeError("The parked revisit path no longer starts from the measured arm")
            arm.execute(path)
            after=self.current()
            pos,ori=pose_gap(target,after)
            body,_=pose_gap(self.phase_body,arm.wait_observation()["base_in_world"])
            self.arm.event("orchard_pregrasp_probe_move",method=role,phase=phase,from_ns=start_ns,
                           to_ns=arm.get_clock().now().nanoseconds,target=list(target),actual=after.tolist(),
                           position_error_m=pos,orientation_error_rad=ori,base_error_m=body)
            if not (pos<=.0015 and ori<=.012 and body<=.004):
                raise RuntimeError("The checked viewpoint motion did not reach its measured endpoint")
            self.phase_time()

        def observe(self,step,suffix="",after=None):
            sample=super().observe(step,suffix,after)
            if suffix or self.phase!="pregrasp" or self.recording or getattr(self,"phase_seen",False):
                return sample
            self.phase_seen=True
            arm=self.arm
            action,e,first=self.phase_vote(step,suffix,sample,"original")
            self.phase_cache=(step,id(sample[0]),action,e)
            if e["accepted"] or action not in (Action.LEFT,Action.RIGHT,Action.ADVANCE):
                return sample
            self.phase_wall_ns=time.monotonic_ns()
            self.phase_start_ns=arm.get_clock().now().nanoseconds
            self.phase_body=np.asarray(first["body"],dtype=float)
            origin=self.current()
            if pose_gap(first["tcp"],origin)[0]>.001 or not self.paper_chain.checks.valid(arm.state()).valid:
                raise RuntimeError("The approved retry needs the original measured collision-clear stationary pregrasp")
            self.phase_time()
            if role=="axial":
                aim=np.asarray(origin).copy()
                aim[:3] -= RETRACTION_M*np.asarray(self.direction)
                start=arm.state()
                outbound=arm.cartesian(start,pose(aim[:3],aim[3:]))
                interim=finish_state(outbound,start)
                inbound=arm.cartesian(interim,pose(origin[:3],origin[3:]))
                self.phase_time(math.ceil((plan_duration(outbound)+plan_duration(inbound)+1.)*1e9))
                self.phase_move(outbound,start,aim,"retreat")
                self.phase_return=(inbound,interim,origin)
            votes=[]
            last=sample
            for k in range(2):
                tag=f"_phase_probe_{k}"
                last=super().observe(step,tag,after=(last[2]+MIN_SPACING_NS-1,last[3]+MIN_SPACING_NS-1))
                action,e,w=self.phase_vote(step,tag,last,"probe",True)
                shift,tilt=pose_gap(origin,w["tcp"])
                at_probe=.015<=shift<=.021 if role=="axial" else shift<=.0015
                if pose_gap(self.current(),w["tcp"])[0]>.001 or tilt>.012 or not at_probe:
                    raise RuntimeError("The retry camera did not measure the settled requested view")
                votes.append(w)
            good=agree(votes,arm.policy.metadata["min_margin"])
            arm.event("orchard_pregrasp_agreement",method=role,step=step,approved=good,
                      original_action=first["action"],original_margin=first["margin"],minimum_margin=arm.policy.metadata["min_margin"],
                      wrist_stamps_ns=[v["wrist_ns"] for v in votes])
            if not good:
                if role=="axial":
                    self.phase_move(*self.phase_return,"restore_without_approval")
                raise RuntimeError("Two fresh observation votes did not approve ADVANCE at the original VLA margin")
            self.phase_authorized=(step,last[2],last[3],origin)
            self.phase_cache=(step,id(last[0]),action,e)
            return last

        def request_action(self,step,images,state,suffix=""):
            cached=getattr(self,"phase_cache",None)
            if not suffix and cached and cached[:2]==(step,id(images)):
                self.phase_cache=None
                return cached[2:]
            return super().request_action(step,images,state,suffix)

        def execute(self,action):
            held=getattr(self,"phase_authorized",None)
            if held:
                if action is not Action.ADVANCE:
                    raise RuntimeError("No non-advance command can use reobserved permission")
                step,wrist,overview,origin=held
                if role=="axial":
                    self.phase_move(*self.phase_return,"restore_for_advance")
                tag="_phase_restored"
                actual=super().observe(step,tag,after=(wrist,overview))
                view=self.frame(self.approach_frame)
                if actual[2]!=view["stamp"] or pose_gap(origin,view["tcp"])[0]>.0015 or pose_gap(self.phase_body,view["base"])[0]>.004:
                    raise RuntimeError("The canonical grasp start was not restored with new evidence")
                clock=join_clock(actual[2],lambda:self.arm.get_clock().now().nanoseconds,
                                 lambda:spin_once(self.arm,timeout_sec=.008))
                if not clock["accepted"]:
                    raise RuntimeError("The restored capture has no current simulator clock")
                now=self.phase_time()
                self.arm.event("orchard_pregrasp_resume",method=role,step=step,verified_age_ns=now-wrist,
                    vote_ns=wrist,restored_ns=actual[2],clock=clock,canonical_frame=view["path"],inputs=fingerprints([Path(view["path"])]))
                self.phase_authorized=None
            return super().execute(action)

    return PhaseProbe


@contextmanager
def enabled(role):
    from . import orchard_deadline_harvest

    with installed("combined"):
        original=orchard_deadline_harvest.bridge
        orchard_deadline_harvest.bridge=lambda base,cfg:wrap(original,base,cfg,role)
        try:
            yield
        finally:
            orchard_deadline_harvest.bridge=original


def run(branch,out):
    from .orchard_wrist_reacquisition import run as trial

    cfg=read(branch/"comparison.json")
    require_hashes(cfg["inputs"])
    role=cfg["reobserve_role"]
    if cfg["reobserve_schema"]!=SCHEMA or role not in ROLES:
        raise ValueError("This retry is specific to the registered software study")
    with enabled(role):
        trial(branch,out)


def batch(root):
    cfg=read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    if cfg["probe_schema"]!=SCHEMA:
        raise ValueError("Missing the fixed observation intervention")
    for job in cfg["runs"]:
        require_hashes(job["inputs"])
        branch=Path(job["branch"])
        parent=branch/f"tree_{job['tree']:03d}"/METHOD/"runs"
        parent.mkdir(exist_ok=True)
        dest=parent/f"tree_{job['tree']:03d}_{WRIST_MODE}"
        done=dest.with_suffix(".exit.json")
        if done.is_file():
            continue
        args=[sys.executable,"-m",__spec__.name,"run","--root",str(branch),"--output",str(dest)]
        print(json.dumps(dict(mode=job["case"],stage="start")),flush=True)
        with dest.with_suffix(".log").open("x",buffering=1) as log:
            rc=subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=False).returncode
        save(done,dict(argv=args,tree=job["tree"],mode=WRIST_MODE,code=rc))
        print(json.dumps(dict(mode=job["case"],exit=rc)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","run"))
    for k in ("root","source","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    a=p.parse_args()
    if a.action=="freeze" and a.source:
        freeze(a.source,a.root)
    elif a.action=="batch":
        batch(a.root)
    elif a.action=="run" and a.output:
        run(a.root,a.output)
    else:
        p.error("Supply a frozen pregrasp failure or isolated output path")
