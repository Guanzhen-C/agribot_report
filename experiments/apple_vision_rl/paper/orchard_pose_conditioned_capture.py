"""Collect collision-checked, tree-disjoint native RGB-D view interventions."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_oblique_views as runner
from .approach_capture import fingerprints, require_hashes
from .joint_stations import digest, read, save
from .orchard_measured_pose_screen import SCHEMA as SCREEN
from .orchard_phase_gate import trigger, VOTE_MARGIN
from .orchard_phase_probe import agree, MAX_SIM_NS, MAX_WALL_NS, MIN_SPACING_NS
from .orchard_pregrasp_scores import evaluate, extract
from .stem_match_plan import comparable, pose_gap


SCHEMA = "orchard-measured-park-phase-view-bank-v1"
SEED = 2026112149
OFFSETS_M = (0., .016, .029)
MENU = runner.MENU
CANONICAL_M = .001
MOTION_ERRORS = (RuntimeError, TimeoutError, ValueError)


def enroll(rows, offsets=OFFSETS_M):
    groups = defaultdict(list)
    for r in rows:
        if r["status"]=="admitted" and not r["known_probe"]:
            groups[r["layout"]].append(r)
    selected = []
    for layout, candidates in sorted(groups.items()):
        parks = {}
        for r in sorted(candidates,key=lambda x:(-x["reserve_mm"],-x["usable_views"],-len(x["common_stow"]),x["key"])):
            parks.setdefault(r["tree"],r)
        trees = sorted(parks,key=lambda t:digest(SEED,layout,t))
        if len(trees)<5:
            raise ValueError("Each canopy must reserve at least two test trees and one calibration tree")
        for i, tree in enumerate(trees):
            row = parks[tree]
            fold = "test" if i<2 else "calibration" if i==2 else "train"
            choices = sorted(MENU,key=lambda a:digest(SEED,tree,"view",a))
            shifts = sorted(offsets,key=lambda x:digest(SEED,tree,"depth",x))
            tasks = [dict(index=k,advance_m=x,order=choices[k:]+choices[:k]) for k,x in enumerate(shifts)]
            selected.append({k:row[k] for k in ("tree","layout","park","site","catalogue","arm_proof","key")} |
                            dict(id=f"t{tree:05d}",fold=fold,contexts=tasks))
    if not selected or len({j["tree"] for j in selected})!=len(selected):
        raise ValueError("An enrolled tree was absent or crossed partitions")
    return sorted(selected,key=lambda j:digest(SEED,"acquire",j["tree"]))


def freeze(screen, reference, root):
    geometry, ref = read(screen), read(reference)
    if geometry["schema"]!=SCREEN or ref["schema"]!=runner.SCHEMA:
        raise ValueError("Need the locked measured-pose screen and the original policy fingerprint")
    jobs = enroll(geometry["rows"])
    repo = Path(__file__).resolve().parents[1]
    meta = (Path(__file__),Path(runner.__file__),Path(ref["chain"]),Path(ref["adapter"]))
    code = [repo/p for p in ("full_local.py","task_vla_rollout.py","task_vla_policy.py","task_vla_wire.py","vla_wire.py",
             "paper/approach_trial.py","paper/orchard_phase_gate.py","paper/orchard_phase_probe.py",
             "paper/contact_trial.py","paper/orchard_pregrasp_scores.py","paper/orchard_deadline_harvest.py")]
    require_hashes(geometry["inputs"])
    inputs = fingerprints([screen,reference,*meta,*code])
    for name in ("chain","adapter"):
        key = ref[name]
        if inputs[key]!=ref["inputs"][key]:
            raise ValueError("Original frozen weights changed")
    for job in jobs:
        cat = read(Path(job["catalogue"]))
        if sum(p["site"]==job["site"] and p["tree"]==job["tree"] for p in cat["sites"])!=1:
            raise ValueError("Geometry screen did not register the enrolled fruit")
        inputs |= cat["fingerprints"]|fingerprints([Path(job["catalogue"]),Path(job["arm_proof"])])
    require_hashes(inputs)
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",dict(schema=SCHEMA,seed=SEED,inputs=inputs,jobs=jobs,chain=ref["chain"],adapter=ref["adapter"],
         menu=MENU,offsets_m=OFFSETS_M,vote_margin=VOTE_MARGIN,max_sim_ns=MAX_SIM_NS,max_wall_ns=MAX_WALL_NS,
         canonical_tolerance_m=CANONICAL_M,source=str(screen),
         scope="Tree-disjoint for this choice study, not necessarily unseen by base training. Stationary acquisition only. "
               "A proposed closer open-jaw pose is checked physically. Menu choices are separately budgeted probes. "
               "No detachment, grasp or inference-driven movement is counted."))
    print(json.dumps(dict(trees=len(jobs),contexts=sum(len(j["contexts"]) for j in jobs),
                          roster=[(j["tree"],j["layout"],j["fold"]) for j in jobs])),flush=True)


def origin_at(canonical, advance_m):
    q = Rotation.from_quat(canonical[3:])
    return np.r_[canonical[:3]+q.apply([0.,0.,advance_m]),canonical[3:]]


def measure(arm, pick, policy, job, out):
    from agribot_hil_apple.harvest import pose
    from task_vla_rollout import quaternion, xyz
    from .approach_trial import snapshot
    from .chain_oracle import finish_state
    from .contact_protocol import OPEN_M
    from .contact_trial import socket
    from .orchard_deadline_harvest import matching_state, plan_duration

    model = pick.model
    if arm.task_sites[model]!=job["site"]:
        raise RuntimeError("Wrong orchard target")
    state = arm.wait_observation()
    body, socket0 = state["base_in_world"], socket(state,model)
    canonical = np.r_[pick.target,pick.q]
    if np.dot(Rotation.from_quat(canonical[3:]).apply([0.,0.,1.]),pick.direction)<.999:
        raise RuntimeError("The checked pregrasp axis changed")
    stamp, signed = (-1,-1), {}

    def clock():
        return arm.get_clock().now().nanoseconds

    def current():
        t = arm.fk()
        return [*xyz(t.position),*quaternion(t.orientation)]

    def at(goal, strict=False):
        scene = arm.wait_observation()
        actual = current()
        if (not arm.parking_engaged or not comparable(actual,scene["base_in_world"],goal,body) or
                (strict and pose_gap(actual,goal)[0]>CANONICAL_M) or
                math.dist(socket(scene,model),socket0)>.001 or
                max(abs(s-1.)*OPEN_M for s in arm.opening())>.0004):
            raise RuntimeError("Measured TCP, parked body, socket or open jaws differ from the checked pose")
        return actual

    def plan(start, goal):
        return arm.cartesian(start,pose(goal[:3],goal[3:]))

    def move(path, start, goal, strict=False):
        if not matching_state(start,arm.state()):
            raise RuntimeError("Checked move does not match the current measured start")
        arm.execute(path)
        return at(goal,strict)

    def rebase(goal, strict=False):
        d, q = pose_gap(current(),goal)
        if d>.00085 or q>.008:
            if d>.043 or q>.19:
                raise RuntimeError("Do not restage from an unverified distant TCP")
            start = arm.state()
            return move(plan(start,goal),start,goal,strict)
        return at(goal,strict)

    def sample(folder, label, goal, lower, strict=False):
        nonlocal stamp
        after = tuple(max(t+MIN_SPACING_NS-1,lower) for t in stamp)
        obs = snapshot(pick,folder/(label+".npz"),goal[:3],after)
        stamp = tuple(obs["matched_ns"])
        raw = obs|dict(phase="pregrasp",socket_world=socket(arm.wait_observation(),model))
        frame = extract(raw,goal,ledger,signed)
        if strict and pose_gap(frame["tcp_in_base"],goal)[0]>CANONICAL_M:
            raise RuntimeError("Return exposure is outside the original handoff position")
        return raw,frame

    def option(folder, name, goal, origin, shifted):
        via = name!="stay"
        returns = shifted or via
        result = dict(status="planner_veto",eligible=False,goal=goal,begin_ns=clock())
        t0,w0 = result["begin_ns"],time.monotonic_ns()
        a,b = None,None
        try:
            initial = arm.state()
            a = plan(initial,goal) if via else None
            mid = finish_state(a,initial) if a else initial
            b = plan(mid,canonical) if returns else None
            paths = [p for p in (a,b) if p is not None]
            result["planned_legs"] = [runner.trajectory_record(p) for p in paths]
            reserve = runner.CAMERA_RESERVE_S+sum(plan_duration(p) for p in paths)
            result["reserved_s"] = reserve
        except MOTION_ERRORS as error:
            result["error"] = str(error)
            return result
        if clock()-t0+math.ceil(reserve*1e9)>MAX_SIM_NS or time.monotonic_ns()-w0>=MAX_WALL_NS:
            result["status"] = "reserve_veto"
            return result
        result.update(status="incomplete",votes=[],views=[])
        try:
            result["actual_out_tcp"] = move(a,initial,goal) if via else at(origin)
            there = clock()
            for k in range(2):
                raw,frame = sample(folder,f"{name}_{k}",goal,there)
                result["views"].append(raw)
                result["votes"].append(evaluate(policy,frame))
            result["voted_advance"] = agree(result["votes"],VOTE_MARGIN)
        except MOTION_ERRORS as error:
            result["observation_error"] = str(error)
        finally:
            try:
                if returns and (not via or "actual_out_tcp" in result):
                    move(b,mid,canonical,True)
                result["return_tcp"] = at(canonical,True)
            except MOTION_ERRORS as error:
                result.update(status="not_restored",error=str(error))
        if result["status"]!="not_restored":
            try:
                result["returned_frame"],_ = sample(folder,name+"_return",canonical,clock(),True)
            except MOTION_ERRORS as error:
                result["return_frame_error"] = str(error)
        t1,w1 = clock(),time.monotonic_ns()
        result.update(end_ns=t1,wall_ns=w1-w0)
        if result["status"]=="not_restored":
            return result
        if "observation_error" in result or "return_frame_error" in result:
            result["status"] = "observation_veto"
        elif not 0<t1-t0<=MAX_SIM_NS or not 0<w1-w0<=MAX_WALL_NS:
            result["status"] = "deadline_veto"
        else:
            result.update(status="measured",eligible=True)
        return result

    for c in job["contexts"]:
        folder = out/f"context_{c['index']:02d}"
        folder.mkdir()
        shifted = c["advance_m"]>0
        origin = origin_at(canonical,c["advance_m"])
        ledger = dict(context=c,body=body,socket_world=socket0,model=model,canonical=canonical.tolist(),
                      origin=origin.tolist(),choices={},status="context_veto")
        restored = False
        try:
            rebase(canonical,True)
            if not pick.paper_chain.checks.valid(arm.state()).valid:
                raise RuntimeError("Canonical start is not collision-clear")
            ledger["at_challenge"] = rebase(origin,True if not shifted else False)
            if not pick.paper_chain.checks.valid(arm.state()).valid:
                raise RuntimeError("Measured challenge endpoint is not collision-clear")
            ledger["initial"],frame = sample(folder,"initial",origin,clock())
            ledger["first"] = evaluate(policy,frame)
            ledger["trigger"] = trigger(ledger["first"]["action"],ledger["first"]["margin"])
            ledger["status"] = "triggered" if ledger["trigger"] else "not_triggered"
            if ledger["trigger"]:
                goals = runner.destinations(origin)
                for name in c["order"]:
                    rebase(origin)
                    result = option(folder,name,goals[name],origin,shifted)
                    ledger["choices"][name] = result
                    if result["status"]=="not_restored":
                        raise RuntimeError("Planned handoff failed; do not try another action from that state")
        except MOTION_ERRORS as error:
            ledger["error"] = str(error)
        finally:
            try:
                ledger["restaged_tcp"] = rebase(canonical,True)
                restored = True
            except MOTION_ERRORS as error:
                ledger["restage_error"] = str(error)
        save(folder/"record.json",ledger)
        arm.event("pose_conditioned_context",index=c["index"],status=ledger["status"],trigger=ledger.get("trigger"),
                  choices={k:v["status"] for k,v in ledger["choices"].items()})
        if not restored:
            break
    return signed


@contextmanager
def scoped_runner():
    # Reuse the original hashed simulation lifecycle without changing past evidence.
    saved = runner.SCHEMA, runner.measure, runner.__spec__
    runner.SCHEMA,runner.measure,runner.__spec__ = SCHEMA,measure,__spec__
    try:
        yield
    finally:
        runner.SCHEMA,runner.measure,runner.__spec__ = saved


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","batch","run"))
    for field in ("root","screen","reference"):
        p.add_argument("--"+field,type=lambda s:Path(s).resolve(),required=field=="root")
    p.add_argument("--job")
    p.add_argument("--fold",choices=("train","calibration","test"))
    a = p.parse_args()
    if a.action=="freeze" and a.screen and a.reference:
        freeze(a.screen,a.reference,a.root)
    else:
        with scoped_runner():
            if a.action=="batch":
                runner.batch(a.root,a.fold)
            elif a.action=="run" and a.job:
                runner.run(a.root,a.job)
            else:
                p.error("Provide both sources or the registered job")
