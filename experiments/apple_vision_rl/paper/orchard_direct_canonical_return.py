"""Remove the redundant return through the stressed pregrasp after a valid retry."""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from . import orchard_oblique_closed_loop as closed
from . import orchard_oblique_mobile_challenge as trial
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_driven_recovery_validation import matched_displacement, STUDY
from .orchard_oblique_mobile import METHOD
from .orchard_oblique_views import CAMERA_RESERVE_S, destinations
from .orchard_phase_gate import RESTORED_FRAME_S, VOTE_MARGIN, timely, trigger, wrap
from .orchard_phase_probe import agree, MAX_SIM_NS, MIN_SPACING_NS
from .stem_match_plan import comparable, pose_gap


REISSUE = "direct-native-canonical-return-v1"


def freeze(parent, out):
    p,proof = parent/"protocol.json",parent/"audited/verified.json"
    old,result = read(p),read(proof)
    if (old["extension"]!=STUDY or not any(r["retry"] and r["retry"]["restored"] and
                r["retry"]["approval"]["approved"] and r["error"]=="No remaining native time for a checked centering attempt"
                for r in result["rows"])):
        raise ValueError("Require observed agreement followed by the redundant measured handoff veto")
    signed = old["inputs"]|result["inputs"]|fingerprints([p,proof,Path(__file__)])
    require_hashes(signed)
    out.mkdir(parents=True,exist_ok=False)
    jobs = []
    for j in old["jobs"]:
        if j["role"]!="retreat":
            continue
        which = Path(j["branch"])
        root = out/j["id"]/which.name
        suffix = Path(f"tree_{j['tree']:03d}")/METHOD
        (root/suffix).mkdir(parents=True)
        c,h,t = (root/"comparison.json",root/suffix/"cohort.json",root/suffix/"trial.json")
        save(c,read(which/"comparison.json")|dict(inputs=signed,direct_return=True))
        save(h,read(which/suffix/"cohort.json"))
        native = read(which/suffix/"trial.json")
        save(t,native|dict(inputs=native["inputs"]|fingerprints([c,h])))
        jobs.append(j|dict(branch=str(root),inputs=fingerprints([c,h,t])))
    save(out/"protocol.json",old|dict(extension=REISSUE,previous=str(p),inputs=signed,jobs=jobs,
         scope="Post-diagnostic same-tree reissue. Same outward view and original approvals, "
               "original limits and fixture, exact canonical endpoint instead of a second return leg."))
    print(json.dumps([j["id"] for j in jobs]),flush=True)


def gate(base, option):
    from agribot_hil_apple.harvest import pose
    from task_vla_wire import Action
    from .chain_oracle import finish_state
    from .contact_trial import socket
    from .orchard_deadline_harvest import plan_duration

    if option!="retreat":
        raise ValueError("The registered direct return only changes the fixed-retreat probe")
    parent = wrap(base,"stay",{},None)

    class DirectReturn(parent):
        def observe(self, step, suffix="", after=None):
            original = base.observe(self,step,suffix,after)
            if suffix or self.phase!="pregrasp" or self.recording or getattr(self,"retry_done",False):
                return original
            images,state,wrist,overview = original[:4]
            wall = time.monotonic_ns()
            action,v = base.request_action(self,step,images,state,"_oblique_initial")
            why = trigger(action.name,v["margin"])
            self.retry_cache = (step,id(images),action,v)
            if why is None:
                return original
            self.retry_done = True
            arm = self.arm
            challenge = unique(arm.report["events"],"phase_challenge_position")
            native = self.frame(self.approach_frame)
            origin,nominal = self.current(),np.r_[self.target,self.q]
            self.retry_base = native["base"]
            self.retry_socket = socket(arm.wait_observation(),self.model)
            self.retry_wall,self.retry_stamp = wall,wrist
            clock = self.retry_clock(wrist)
            if challenge is None or not comparable(nominal,self.retry_base,challenge["initial"],self.retry_base):
                raise RuntimeError("Cannot reconstruct the original checked pregrasp")
            arm.event("oblique_gate_trigger",reason=why,step=step,model=self.model,option=option,
                      origin=origin.tolist(),canonical=nominal.tolist(),body=self.retry_base,
                      action=action.name,margin=v["margin"],accepted=v["accepted"],scores=v["scores"],
                      wrist_ns=wrist,overview_ns=overview,tcp=native["tcp"],raw=native["path"],
                      encoded=str(arm.output_dir/v["model_input"]),clock=clock)
            self.retry_tick()
            start = arm.state()
            if (not comparable(origin,self.retry_base,native["tcp"],self.retry_base) or
                    not self.paper_chain.checks.valid(start).valid):
                raise RuntimeError("Initial active view is not at the admitted parked state")
            goal = np.asarray(destinations(origin)[option])
            outward = arm.cartesian(start,pose(goal[:3],goal[3:]))
            middle = finish_state(outward,start)
            backwards = arm.cartesian(middle,pose(nominal[:3],nominal[3:]))
            duration = plan_duration(outward)+plan_duration(backwards)
            required = duration+CAMERA_RESERVE_S
            now = self.retry_tick(required)
            arm.event("oblique_gate_plan",option=option,goal=goal.tolist(),return_goal=nominal.tolist(),
                      planned_motion_s=duration,reserve_s=required,decision_ns=now,elapsed_wall_ns=time.monotonic_ns()-wall)
            self.retry_move((outward,start,goal),"out",plan_duration(backwards)+RESTORED_FRAME_S)
            last = original
            votes = []
            approved = False
            try:
                for i in range(2):
                    tag = f"_oblique_vote_{i}"
                    last = base.observe(self,step,tag,after=tuple(t+MIN_SPACING_NS-1 for t in last[2:4]))
                    _,v,receipt = self.retry_view(step,tag,last,goal)
                    votes.append(receipt)
                approved = agree(votes,VOTE_MARGIN)
                arm.event("oblique_gate_agreement",approved=approved,source_ns=[q["wrist_ns"] for q in votes])
            finally:
                self.retry_move((backwards,middle,nominal),"return",RESTORED_FRAME_S if approved else 0.)
            if not approved:
                raise RuntimeError("Two genuine ADVANCE votes were not present at the selected view")
            restored = base.observe(self,step,"_oblique_restored",after=last[2:4])
            frame = self.frame(self.approach_frame)
            receipt = self.retry_clock(restored[2])
            now = self.retry_tick()
            d,q = pose_gap(frame["tcp"],nominal)
            if (d>.001 or not comparable(frame["tcp"],frame["base"],nominal,self.retry_base) or
                    math.dist(socket(arm.wait_observation(),self.model),self.retry_socket)>.001):
                raise RuntimeError("No exact synchronized canonical return in the original time limit")
            arm.event("oblique_gate_restored",option=option,raw=frame["path"],source_ns=last[2],
                      wrist_ns=restored[2],initial_ns=wrist,clock=receipt,granted_ns=now,
                      wall_ns=time.monotonic_ns()-wall,return_m=d,return_rad=q)
            self.retry_cache = (step,id(last[0]),Action.ADVANCE,v)
            return last

    return DirectReturn


def validate(trace,job,meta,signed):
    from .orchard_phase_probe_evidence import vote

    r = unique(trace,"oblique_gate_trigger")
    p = unique(trace,"oblique_gate_plan")
    agreement = unique(trace,"oblique_gate_agreement")
    returned = unique(trace,"oblique_gate_restored")
    votes = [e for e in trace if e["event"]=="phase_gate_vote"]
    motion = [e for e in trace if e["event"]=="phase_gate_motion"]
    if r is None:
        if any((p,agreement,returned,votes,motion)):
            raise ValueError("Unexpected recovery without an original phase trigger")
        return None
    first,canonical = r["wrist_ns"],r["canonical"]
    goal = destinations(np.asarray(r["origin"]))["retreat"]
    challenge = unique(trace,"phase_challenge_position")
    if (r["option"]!=job["role"] or r["option"]!="retreat" or trigger(r["action"],r["margin"])!=r["reason"] or
            challenge is None or challenge["present_ns"]>=first or
            not comparable(canonical,r["body"],challenge["initial"],r["body"]) or len(votes)>2):
        raise ValueError("Direct return is not tied to the genuine, unmodified phase condition")
    if any(max(pose_gap(x,y))>1e-9 for x,y in
           ([] if p is None else [(p["goal"],goal),(p["return_goal"],canonical)])):
        raise ValueError("The planned outward or restored pose differs from the registered geometry")
    if p and (p["reserve_s"]!=p["planned_motion_s"]+CAMERA_RESERVE_S or
              not timely(first,p["decision_ns"],p["elapsed_wall_ns"],p["reserve_s"])):
        raise ValueError("The preplanned pair violated the fixed original budget")
    if (not p and (motion or votes)) or len(motion)>2 or (votes and not motion):
        raise ValueError("The view or return was not collision-checked beforehand")
    for event,key,want in zip(motion,("out","return"),(goal,canonical)):
        if (event["leg"]!=key or max(pose_gap(event["target"],want))>1e-9 or
                not comparable(event["actual"],r["body"],want,r["body"]) or
                not first<=event["from_ns"]<=event["to_ns"]<=first+MAX_SIM_NS):
            raise ValueError("The actual path did not end directly at canonical staging")
    for a,b in zip([r,*votes],votes):
        if min(b[k]-a[k] for k in ("wrist_ns","overview_ns"))<MIN_SPACING_NS:
            raise ValueError("Reused native camera exposure")
        if not comparable(b["tcp"],b["base"],goal,r["body"]):
            raise ValueError("The VLA vote did not use the planned viewpoint")
    for f in (r,*votes):
        vote(f|dict(files=fingerprints(map(Path,[f["raw"],f["encoded"]])),body=f.get("body",f.get("base"))),
             meta,trace,signed)
        c = f["clock"]
        if not c["accepted"] or c["image_ns"]!=f["wrist_ns"] or not timely(first,c["after_ns"],c["elapsed_wall_ns"]):
            raise ValueError("Native input clocks were not in the authoritative observation interval")
    if agreement and (agreement["approved"]!=agree(votes,VOTE_MARGIN) or
                      agreement["source_ns"]!=[f["wrist_ns"] for f in votes]):
        raise ValueError("The original model did not issue the logged agreement")
    accept = unique(trace,"task_policy_step",step=r["step"])
    if accept is not None and returned is None:
        raise ValueError("Bypassed the canonical frame")
    if returned:
        raw = Path(returned["raw"])
        pair = unique(trace,"native_optical_joint_sync",frame=str(raw),accepted=True)
        if pair is None:
            raise ValueError("Return frame lacks independent arm/camera synchronization")
        signed[str(raw)] = pair["sha256"]
        require_hashes({str(raw):pair["sha256"]})
        with np.load(raw,allow_pickle=False) as im:
            if (int(im["depth_stamp_ns"])!=returned["wrist_ns"] or
                    not comparable(im["tcp_in_base"],im["base_in_world"],canonical,r["body"]) or
                    pose_gap(im["tcp_in_base"],canonical)[0]>.001):
                raise ValueError("Raw return is not in the correct physical grasp frame")
        clock = returned["clock"]
        if (not agreement or not agreement["approved"] or len(motion)!=2 or not accept or
                accept["action"]!="ADVANCE" or not accept["accepted"] or accept["guard_state"]!="pregrasp" or
                accept["model_input"]!=str(Path(votes[-1]["encoded"]).relative_to(raw.parents[2])) or
                not accept["wrist_stamp_ns"]==votes[-1]["wrist_ns"]==returned["source_ns"]<returned["wrist_ns"]==
                clock["image_ns"]<=clock["after_ns"]<=returned["granted_ns"] or returned["initial_ns"]!=first or
                not clock["accepted"] or not timely(first,returned["granted_ns"],returned["wall_ns"])):
            raise ValueError("Original VLA and returned frame do not jointly authorize progression")
    return dict(initial=r,plan=p,approval=agreement,votes=votes,motion=motion,restored=returned)


@contextmanager
def install():
    watch = closed.gate,closed.validate_motion
    with matched_displacement():
        spec = trial.__spec__
        closed.gate,closed.validate_motion,trial.__spec__ = gate,validate,__spec__
        try:
            yield
        finally:
            closed.gate,closed.validate_motion = watch
            trial.__spec__ = spec


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","run","audit"))
    for k in ("root","previous","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--job")
    a = p.parse_args()
    if a.action=="freeze" and a.previous:
        freeze(a.previous,a.root)
    elif read(a.root/"protocol.json")["extension"]==REISSUE:
        with install():
            if a.action=="batch":
                trial.batch(a.root)
            elif a.action=="run" and a.job:
                trial.run(a.root,a.job)
            elif a.action=="audit" and a.output:
                trial.audit(a.root,a.output)
            else:
                p.error("Supply the locked direct return run")
