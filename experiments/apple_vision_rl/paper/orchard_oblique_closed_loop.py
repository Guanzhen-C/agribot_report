"""Run and audit a fresh, same-tree physical test of one oblique-view choice."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import digest, read, save
from .orchard_oblique_views import CAMERA_RESERVE_S, destinations
from .orchard_phase_gate import RESTORED_FRAME_S, VOTE_MARGIN, timely, trigger, wrap
from .orchard_phase_probe import agree, MAX_SIM_NS, MIN_SPACING_NS
from .stem_match_plan import comparable, pose_gap


SCHEMA = "checked-oblique-same-tree-physical-contrast-v1"


def freeze(bank, root):
    data = read(bank)
    lock = Path(data["config"])
    cfg = read(lock)
    candidates = []
    for r in data["rows"]:
        y = r["outcomes"]
        if (r["fold"]=="diagnostic" and r["context"]["jaw_offset_m"]==0. and
                r["trigger"]=="premature_close" and y.get("stay") is False and y.get("retreat") is False):
            for side in ("minus","plus"):
                if y.get("aimed_"+side) and y.get("oblique_"+side) is False:
                    candidates.append((r,side))
    if len(candidates)!=1:
        raise ValueError("Register the unique previously observed change at the same translation")
    row, side = candidates[0]
    scene = Path(row["record"]).parents[1]/"scene"
    inputs = data["inputs"]|fingerprints([bank,lock,Path(__file__),scene/"vehicle.urdf",scene/"world.sdf",
                  scene/"rdk"/"arm_moveit.yaml",scene/"rdk"/"mission.json",
                  Path(__file__).with_name("orchard_phase_parked.py")])
    require_hashes(inputs)
    roles = ["native","stay","retreat","oblique_"+side,*["aimed_"+side]*3]
    jobs = sorted((dict(role=k,id=f"{k}_{i}") for i,k in enumerate(roles)),
                  key=lambda j:digest(2026112147,"live role",j["id"],row["tree"]))
    root.mkdir(exist_ok=False,parents=True)
    save(root/"protocol.json",dict(schema=SCHEMA,inputs=inputs,tree=row["tree"],site=row["site"],
         scene=str(scene),adapter=cfg["adapter"],jobs=jobs,origin=row["initial"]["path"],
         scope="Previously exposed single-tree parked diagnostic, not generalization or mobile recovery. "
         "All views and subsequent actions are inferred anew, never replayed from the bank."))
    print(json.dumps(dict(tree=row["tree"],roles=[j["id"] for j in jobs])),flush=True)


def gate(base, option):
    from agribot_hil_apple.harvest import pose
    from task_vla_wire import Action
    from .chain_oracle import finish_state
    from .contact_trial import socket
    from .orchard_deadline_harvest import plan_duration

    parent = wrap(base,"stay",{},None)

    class ObliqueGate(parent):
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
            native = self.frame(self.approach_frame)
            origin = self.current()
            self.retry_base = native["base"]
            self.retry_socket = socket(arm.wait_observation(),self.model)
            self.retry_wall,self.retry_stamp = wall,wrist
            clock = self.retry_clock(wrist)
            arm.event("oblique_gate_trigger",reason=why,step=step,model=self.model,option=option,
                      origin=origin.tolist(),body=self.retry_base,action=action.name,margin=v["margin"],
                      accepted=v["accepted"],scores=v["scores"],wrist_ns=wrist,overview_ns=overview,
                      tcp=native["tcp"],raw=native["path"],encoded=str(arm.output_dir/v["model_input"]),clock=clock)
            self.retry_tick()
            start = arm.state()
            if (not comparable(origin,self.retry_base,native["tcp"],self.retry_base) or
                    not self.paper_chain.checks.valid(start).valid):
                raise RuntimeError("The original exposure is not at the checked current pregrasp pose")
            goal = np.asarray(destinations(origin)[option])
            outward,inward,middle = None,None,None
            duration = 0.
            if option!="stay":
                outward = arm.cartesian(start,pose(goal[:3],goal[3:]))
                middle = finish_state(outward,start)
                inward = arm.cartesian(middle,pose(origin[:3],origin[3:]))
                duration = plan_duration(outward)+plan_duration(inward)
            required = duration+CAMERA_RESERVE_S
            now = self.retry_tick(required)
            arm.event("oblique_gate_plan", option=option,goal=goal.tolist(),planned_motion_s=duration,
                      reserve_s=required,decision_ns=now,elapsed_wall_ns=time.monotonic_ns()-wall)
            if outward is not None:
                self.retry_move((outward,start,goal),"out",plan_duration(inward)+RESTORED_FRAME_S)
            approved = False
            votes, last = [],original
            try:
                for index in range(2):
                    tag = f"_oblique_vote_{index}"
                    last = base.observe(self,step,tag,after=tuple(t+MIN_SPACING_NS-1 for t in last[2:4]))
                    _,v,record = self.retry_view(step,tag,last,goal)
                    votes.append(record)
                approved = agree(votes,VOTE_MARGIN)
                arm.event("oblique_gate_agreement",approved=approved,source_ns=[v["wrist_ns"] for v in votes])
            finally:
                if inward is not None:
                    self.retry_move((inward,middle,origin),"return",RESTORED_FRAME_S if approved else 0.)
            if not approved:
                raise RuntimeError("Two genuine ADVANCE votes were not present at the selected view")
            restored = base.observe(self,step,"_oblique_restored",after=last[2:4])
            canon = self.frame(self.approach_frame)
            receipt = self.retry_clock(restored[2])
            now = self.retry_tick()
            d, q = pose_gap(canon["tcp"],origin)
            if (not comparable(canon["tcp"],canon["base"],origin,self.retry_base) or
                    math.dist(socket(arm.wait_observation(),self.model),self.retry_socket)>.001):
                raise RuntimeError("Restoration lost the original checked geometry or fruit")
            arm.event("oblique_gate_restored",option=option,raw=canon["path"],source_ns=last[2],
                      wrist_ns=restored[2],initial_ns=wrist,clock=receipt,granted_ns=now,
                      wall_ns=time.monotonic_ns()-wall,return_m=d,return_rad=q)
            self.retry_cache = (step,id(last[0]),Action.ADVANCE,v)
            return last

    return ObliqueGate


def run(root, ident):
    import rclpy
    from full_local import start_stack, TaskHarvester
    from vla_wire import connect_vla
    from .contact_protocol import OPEN_M
    from .orchard_phase_parked import make_pick

    cfg = read(root/"protocol.json")
    if (cfg["schema"]!=SCHEMA or
            (os.getenv("ROS_LOCALHOST_ONLY"),os.getenv("ROS_DOMAIN_ID"))!=("1","96")):
        raise RuntimeError("A physical probe may run only in the private Gazebo world")
    require_hashes(cfg["inputs"])
    job, = [j for j in cfg["jobs"] if j["id"]==ident]
    scene = Path(cfg["scene"])
    mission = read(scene/"rdk"/"mission.json")
    if (mission["can_required_for_motion"] or mission["hpm6750_enabled"] or
            mission["paper_target_site"]!=cfg["site"]):
        raise RuntimeError("The registered fruit changed or a real hardware path was enabled")
    out = root/ident
    out.mkdir(exist_ok=False)
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    rclpy.init()
    try:
        with ExitStack() as stack:
            policy = stack.enter_context(connect_vla(Path(cfg["adapter"]),out/"vla.log",whole_task=True))
            if (policy.metadata["adapter_sha256"]!=cfg["inputs"][cfg["adapter"]] or
                    policy.metadata["min_margin"]!=VOTE_MARGIN or not policy.metadata["supports_annotated_target"]):
                raise RuntimeError("The annotated VLA or original margin changed")
            start_stack(stack,scene,out,True)
            arm = TaskHarvester(scene/"rdk",out,policy,0.,"left")
            arm.task_manifest["paper_pregrasp_retry"] = True
            try:
                arm.parking_fixture(True)
                arm.transit_hold(False)
                arm.fingers(OPEN_M)
                base = make_pick()
                pick = base if job["role"]=="native" else gate(base,job["role"])
                requested, = arm.candidates()
                pick(arm,requested,"left",out/"whole_task").run()
            except Exception as error:
                arm.event("oblique_physical_trial_stopped",error=str(error))
                raise
            finally:
                if arm.parking_engaged and not arm.report.get("held_fruit"):
                    arm.parking_fixture(False)
                arm.destroy_node()
    finally:
        rclpy.try_shutdown()


def batch(root):
    from .collect import simulation_slot

    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    with simulation_slot():
        for j in cfg["jobs"]:
            path = root/j["id"]
            done = path.with_suffix(".exit.json")
            if done.is_file():
                continue
            args = [sys.executable,"-m",__spec__.name,"run","--root",str(root),"--job",j["id"]]
            with path.with_suffix(".log").open("x",buffering=1) as log:
                print(json.dumps(j|dict(status="start")),flush=True)
                code = subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=False).returncode
            save(done,j|dict(code=code,argv=args))
            print(json.dumps(j|dict(code=code)),flush=True)


def validate_motion(trace, job, meta, signed):
    from .orchard_phase_native_evidence import canonical_ok
    from .orchard_phase_probe_evidence import vote

    initial = unique(trace,"oblique_gate_trigger")
    plan = unique(trace,"oblique_gate_plan")
    approval = unique(trace,"oblique_gate_agreement")
    restored = unique(trace,"oblique_gate_restored")
    votes = [e for e in trace if e["event"]=="phase_gate_vote"]
    motion = [e for e in trace if e["event"]=="phase_gate_motion"]
    if not initial:
        if plan or approval or restored or votes or motion:
            raise ValueError("An untriggered or native run used the proposed gate")
        return None
    option = job["role"]
    start = initial["wrist_ns"]
    if (option=="native" or initial["option"]!=option or
            trigger(initial["action"],initial["margin"])!=initial["reason"] or len(votes)>2):
        raise ValueError("The selected action did not follow the original phase veto")
    goal = destinations(np.asarray(initial["origin"]))[option]
    for prev,next_ in zip([initial,*votes],votes):
        if min(next_[k]-prev[k] for k in ("wrist_ns","overview_ns"))<MIN_SPACING_NS:
            raise ValueError("A probe does not have new synchronized observations")
    for f in [initial,*votes]:
        vote(f|dict(files=fingerprints([Path(f["raw"]),Path(f["encoded"])]),body=f.get("body",f.get("base"))),
             meta,trace,signed)
        clock = f["clock"]
        if (not clock["accepted"] or clock["image_ns"]!=f["wrist_ns"] or
                not timely(start,clock["after_ns"],clock["elapsed_wall_ns"])):
            raise ValueError("A native inference was out of its accepted exposure window")
    if plan and (plan["option"]!=option or pose_gap(plan["goal"],goal)[0]>1e-9 or
                 pose_gap(plan["goal"],goal)[1]>1e-9 or
                 plan["reserve_s"]!=plan["planned_motion_s"]+CAMERA_RESERVE_S or
                 not timely(start,plan["decision_ns"],plan["elapsed_wall_ns"],plan["reserve_s"])):
        raise ValueError("The selected action was not the registered, time-bounded geometry")
    if ((motion or votes) and not plan or len(motion)>2 or
            (option=="stay" and motion) or (option!="stay" and votes and not motion)):
        raise ValueError("There were unplanned wrist movements or view votes")
    for m,label,want in zip(motion,("out","return"),(goal,initial["origin"])):
        if (m["leg"]!=label or not start<=m["from_ns"]<=m["to_ns"]<=start+MAX_SIM_NS or
                pose_gap(m["target"],want)[0]>1e-9 or pose_gap(m["target"],want)[1]>1e-9 or
                not canonical_ok(m["actual"],initial["body"],want,initial["body"])):
            raise ValueError("The planned and measured probe motion do not agree")
    if any(not canonical_ok(v["tcp"],v["base"],goal,initial["body"]) for v in votes):
        raise ValueError("A fresh vote was outside its designated checked viewpoint")
    if approval and (approval["approved"]!=agree(votes,VOTE_MARGIN) or
                     approval["source_ns"]!=[v["wrist_ns"] for v in votes]):
        raise ValueError("The original VLA did not issue the logged agreement")
    allowed = unique(trace,"task_policy_step",step=initial["step"])
    if not restored and allowed:
        raise ValueError("The wrist was not restored before continuation")
    if restored:
        raw = Path(restored["raw"])
        p = unique(trace,"native_optical_joint_sync",frame=str(raw),accepted=True)
        if not p:
            raise ValueError("No synchronized return exposure")
        require_hashes({str(raw):p["sha256"]})
        signed[str(raw)] = p["sha256"]
        with np.load(raw,allow_pickle=False) as data:
            stamp = int(data["depth_stamp_ns"])
            pos = comparable(data["tcp_in_base"],data["base_in_world"],initial["origin"],initial["body"])
        if (not pos or not approval or not approval["approved"] or
                (option!="stay" and len(motion)!=2) or not allowed or
                allowed["guard_state"]!="pregrasp" or allowed["action"]!="ADVANCE" or not allowed["accepted"] or
                allowed["wrist_stamp_ns"]!=votes[-1]["wrist_ns"] or allowed["model_input"]!=
                str(Path(votes[-1]["encoded"]).relative_to(raw.parents[2])) or
                not allowed["wrist_stamp_ns"]==restored["source_ns"]<stamp==restored["wrist_ns"]==
                restored["clock"]["image_ns"]<=restored["clock"]["after_ns"]<=restored["granted_ns"] or
                restored["initial_ns"]!=start or not restored["clock"]["accepted"] or
                not timely(start,restored["granted_ns"],restored["wall_ns"])):
            raise ValueError("The allowed ADVANCE bypassed the genuine agreement or return pose")
    return dict(initial=initial,plan=plan,votes=votes,approval=approval,motion=motion,restored=restored)


def audit(root):
    lock = root/"protocol.json"
    cfg = read(lock)
    signed = cfg["inputs"]|fingerprints([lock,Path(__file__)])
    require_hashes(signed)
    rows = []
    for job in cfg["jobs"]:
        out = root/job["id"]
        end,log = out.with_suffix(".exit.json"),out.with_suffix(".log")
        signed |= fingerprints([end,log])
        result = read(end)
        receipt = out/"harvest.json"
        row = job | dict(code=result["code"],retry=None,completed=False,bilateral=False,deposit=False)
        if receipt.is_file():
            h = read(receipt)
            signed |= fingerprints([receipt])
            events = h["events"]
            meta = h["vla"]
            if (meta["adapter_sha256"]!=cfg["inputs"][cfg["adapter"]] or meta["min_margin"]!=VOTE_MARGIN):
                raise ValueError("Closed-loop adapter did not match the recorded bank")
            retry = validate_motion(events,job,meta,signed)
            complete, deposited, contact, detached = (unique(events,k) for k in (
                "vla_task_completed","fruit_deposited","stem_contacts_confirmed","stem_detached_from_tree"))
            if complete:
                order = [contact,detached,deposited,complete]
                if (result["code"] or not all(order) or any(e["model"]!=complete["model"] for e in order) or
                        sorted(events.index(e) for e in order)!=[events.index(e) for e in order] or
                        (retry and not retry["restored"])):
                    raise ValueError("A reported completion lacks correctly ordered physical contact and transfer")
            row |= dict(retry=retry,completed=bool(complete),bilateral=bool(contact),deposit=bool(deposited),
                        error=next((e["error"] for e in reversed(events) if e["event"]==
                              "oblique_physical_trial_stopped"),None),
                        phases=[e["action"] for e in events if e["event"]=="task_action_executed"])
        rows.append(row)
    save(root/"verified.json",dict(inputs=signed,rows=rows,tree=cfg["tree"],scope=cfg["scope"]))
    print(json.dumps([dict(role=r["role"],completed=r["completed"],deposit=r["deposit"],error=r.get("error"),
                          started=bool(r["retry"]),restored=bool((r["retry"] or {}).get("restored")))
                     for r in rows]),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","run","audit"))
    for k in ("root","bank"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    p.add_argument("--job")
    a = p.parse_args()
    if a.action=="freeze" and a.bank:
        freeze(a.bank,a.root)
    elif a.action=="batch":
        batch(a.root)
    elif a.action=="run" and a.job:
        run(a.root,a.job)
    elif a.action=="audit":
        audit(a.root)
    else:
        p.error("Provide the verified bank or a registered closed-loop job")
