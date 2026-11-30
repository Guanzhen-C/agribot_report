"""Acquire alternative physical two-anchor paths to the same open terminal pose."""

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
from scipy.spatial.transform import Rotation

from .approach_capture import fingerprints, require_hashes
from .collect import EXPERIMENT, simulation_slot
from .joint_stations import digest, read, save
from .orchard_confirmation_cohort import SCHEMA as RESERVED
from .orchard_contact_bank import SCHEMA as CONTACT, isolated


SCHEMA = "measured-independent-anchor-routes-v68"
SEED = 2026112168
DIAGNOSTIC = (137, 18)
MENU = ("forward", "axial", "aimed_minus", "aimed_plus")
PROFILES = ("natural", "minus", "plus")
SIDE_M = .012
AXIAL_M = .018
RETREAT_M = .022
STAGE_M = .016
T_SIM_NS = 8_000_000_000
T_WALL_NS = 12_000_000_000
HERE = Path(__file__).resolve().parent


def routes(origin, terminal):
    frame = Rotation.from_quat(origin[3:])
    start, goal = np.asarray(origin[:3]), np.asarray(terminal[:3])

    def aim(x, y, retreat, angle):
        at = start+frame.apply([x, y, retreat])
        if angle:
            toward = float(frame.inv().apply(goal-at)[2])
            ori = frame*Rotation.from_rotvec([math.atan2(y, toward), 0., 0.])
        else:
            ori = frame
        return [*at.tolist(), *ori.as_quat().tolist()]

    bank = {
        "forward": (list(origin), aim(0., 0., AXIAL_M, False)),
        "axial": (aim(0., 0., -RETREAT_M, False), aim(0., 0., AXIAL_M-RETREAT_M, False)),
    }
    for side, y in (("minus", -SIDE_M), ("plus", SIDE_M)):
        bank["aimed_"+side] = (aim(0., y, -RETREAT_M, True), aim(0., y, AXIAL_M-RETREAT_M, True))
    return {name:[a,b,list(terminal),list(origin)] for name, (a,b) in bank.items()}


def freeze(prior, independent, out):
    parent, blind = read(prior), read(independent)
    if parent["schema"] != CONTACT or blind["schema"] != RESERVED:
        raise ValueError("Require the independent contact development and blind rosters")
    rejected = {r["tree"] for r in blind["rows"]}
    if rejected.intersection(j["tree"] for j in parent["jobs"]):
        raise ValueError("The blind cohort cannot supply training views")
    deps = ("orchard_same_pose_branch_probe.py", "orchard_branch_view_design.py", "orchard_oblique_views.py",
            "contact_trial.py", "approach_trial.py", "stem_match_trial.py", "chain_oracle.py")
    signed = parent["inputs"] | blind["inputs"] | fingerprints([prior, independent, Path(__file__),
             *[HERE/s for s in deps]])
    require_hashes(signed)
    jobs = []
    for row in parent["jobs"]:
        tree = row["tree"]
        order = sorted(MENU, key=lambda name:digest(SEED,tree,"choice",name))
        profile = sorted(PROFILES, key=lambda name:digest(SEED,tree,"profile",name))
        jobs.append({k:v for k,v in row.items() if k!="probes"} |
                    dict(order=order, profiles=profile, mechanism_pilot=tree in DIAGNOSTIC))
    jobs.sort(key=lambda j:(0, DIAGNOSTIC.index(j["tree"])) if j["mechanism_pilot"] else
              (1, digest(SEED,j["tree"])))
    out.mkdir(parents=True, exist_ok=False)
    save(out/"protocol.json", dict(schema=SCHEMA, inputs=signed, catalogue=parent["catalogue"],
         chain=parent["chain"], groups=parent["groups"], jobs=jobs, excluded=sorted(rejected),
         module="Local acquisition: no VLA vote is replaced, no jaw closure, no loaded or driven trial.",
         deadline=dict(sim_ns=T_SIM_NS, wall_ns=T_WALL_NS)))
    print(json.dumps(dict(trees=len(jobs), profiles=len(jobs)*len(PROFILES),
                         scheduled=len(jobs)*len(PROFILES)*len(MENU))), flush=True)


def measured(arm):
    from task_vla_rollout import quaternion, xyz

    p = arm.fk()
    return [*xyz(p.position),*quaternion(p.orientation)]


def sample_branch(arm, pick, fixture, poses, base, out, first, at):
    from agribot_hil_apple.harvest import pose
    from .approach_trial import snapshot
    from .chain_oracle import finish_state
    from .orchard_deadline_harvest import matching_state, plan_duration
    from .orchard_oblique_views import trajectory_record
    from .stem_match_plan import pose_gap

    begin, wall = arm.get_clock().now().nanoseconds, time.monotonic_ns()
    row = dict(goals=poses, status="planning", begin_ns=begin, wall_start_ns=wall, frames={})
    state = arm.state()
    expected = at(poses[-1])
    legs = []
    try:
        for goal in poses:
            if max(pose_gap(expected, goal)) < 1e-6:
                nxt = None
            else:
                nxt = arm.cartesian(state, pose(goal[:3], goal[3:]))
            legs.append((state,nxt))
            if nxt is not None:
                state = finish_state(nxt, state)
            expected = goal
    except (RuntimeError, TimeoutError, ValueError) as error:
        return row | dict(status="planner_rejected", error=str(error))
    row["legs"] = [trajectory_record(p) if p is not None else None for _,p in legs]
    reserve = sum(plan_duration(p)+.31 for _,p in legs[:-1] if p is not None)+1.24
    row["reserved_s"] = reserve
    if arm.get_clock().now().nanoseconds-begin+round(reserve*1e9)>T_SIM_NS or time.monotonic_ns()-wall>=T_WALL_NS:
        return row | dict(status="budget_rejected")
    returned, reached = False, 0
    stamps = first["matched_ns"]
    try:
        for name, goal, (start, route) in zip(("first","second","terminal","restored"), poses, legs, strict=True):
            if not matching_state(start,arm.state()):
                raise RuntimeError("A planned leg does not start at the current measured joint state")
            if route is not None:
                arm.execute(route)
            actual = at(goal)
            reached += 1
            if name=="restored":
                row["restored_pose"] = actual
                returned = True
                break
            s = snapshot(pick, out/(name+".npz"), goal[:3], stamps)
            at(goal)
            stamps = s["matched_ns"]
            row["frames"][name] = s
            if name=="terminal":
                row["frame_end_ns"] = max(stamps)
                row["elapsed_s"] = (max(stamps)-begin)*1e-9
                row["elapsed_wall_s"] = (time.monotonic_ns()-wall)*1e-9
                row["truth_at_terminal"] = fixture.measure()
        row["status"] = ("measured" if row["elapsed_s"]<=T_SIM_NS*1e-9 and
                         row["elapsed_wall_s"]<=T_WALL_NS*1e-9 else "motion_budget_exceeded")
    except (RuntimeError, TimeoutError, ValueError) as error:
        row["status"], row["error"] = "lost_common_pose", str(error)
    row["returned"] = returned
    row["reached_legs"] = reached
    row["base"] = base
    return row


def acquire(arm, manifest, cat, job, out):
    from task_vla_rollout import WholePick
    from task_vla_wire import Action
    from .approach_trial import snapshot
    from .chain_sweep import PREGRASP_DISTANCE
    from .contact_protocol import OPEN_M
    from .contact_trial import move
    from .orchard_branch_view_design import design, stem_rays
    from .orchard_same_pose_branch_probe import FIX_LENGTHS, FIX_R, STASH, fixture_name, planning_fixture, position_fixture
    from .stem_match_plan import comparable, pose_gap
    from .stem_match_trial import TreeFixture
    from .terminal_view_capture import compose
    from .wood_visibility import WoodVisibility

    base0 = arm.wait_observation()["base_in_world"]
    angle = Rotation.from_quat(base0[3:]).as_euler("xyz")[2]
    if (math.dist(base0[:2],job["park"][:2])>.06 or
            abs(math.remainder(angle-job["park"][2],math.tau))>.10):
        raise RuntimeError("The vehicle did not settle at the locked parked pose")
    models = arm.candidates()
    if len(models)!=1 or len(models[0])!=1:
        raise RuntimeError("Require one independently registered original fruit")
    pick = WholePick(arm,models[0],"left",out/"unused_task")
    arm.parking_fixture(True)
    active = None
    try:
        # Use the existing open restraint only during the observational experiment.
        arm.transit_hold(True)
        pick.execute(Action.PREGRASP)
        fixture = TreeFixture(arm,pick.model)
        stem_m = manifest["fruit_socket_to_branch_m"][pick.model]
        base = arm.wait_observation()["base_in_world"]
        canonical = [*pick.target.tolist(), *list(pick.q)]
        start = [*(pick.target+STAGE_M*pick.direction).tolist(), *list(pick.q)]
        terminal = [*(pick.target+PREGRASP_DISTANCE*pick.direction).tolist(), *list(pick.q)]
        menu = routes(start, terminal)
        wood = read(Path(cat["wood_cache"]))
        mesh = WoodVisibility(np.asarray(wood["vertices_in_world"])[np.asarray(wood["triangles"])])
        stem = stem_rays(fixture.nominal[:3],Rotation.from_quat(fixture.nominal[3:]),stem_m)
        draft = design(np.asarray(compose(base,canonical)),stem,mesh)
        proposal = draft["proposals"]
        shapes = {(g["radius_m"],g["length_m"]) for g in proposal.values()}
        paired = (set(proposal)=={"plus","minus"} and len(shapes)==1 and
                  all(r==FIX_R and l in FIX_LENGTHS for r,l in shapes))
        identity = dict(tree=job["tree"], site=job["site"], model=pick.model, base=base, origin=start,
                        terminal=terminal, stem_length_m=stem_m, stem_pose=fixture.nominal,
                        branch_design=draft, matched_pair=paired, open_restraint=True)
        save(out/"setup.json", identity)

        def at(where):
            now = arm.wait_observation()
            tool = measured(arm)
            native = next(p for p in now["fruits"] if p["model"]==pick.model)
            if (not arm.parking_engaged or arm.transit_status is not True or
                    not comparable(tool,now["base_in_world"],where,base) or
                    math.dist(native["socket_in_world"],fixture.nominal[:3])>.001 or
                    max(abs(v-1.)*OPEN_M for v in arm.opening())>.0004):
                raise RuntimeError("Measured arm, base, target or open restraint drifted")
            return tool

        old_stamp = (-1,-1)
        for profile in job["profiles"]:
            c = out/profile
            c.mkdir()
            if profile!="natural" and not paired:
                save(c/"case.json",dict(profile=profile,status="no_matched_fixture", options={}))
                continue
            move(arm,np.asarray(canonical[:3]),canonical[3:])
            at(canonical)
            observed_fixture = None
            if profile!="natural":
                g = proposal[profile]
                name = fixture_name(g["length_m"])
                planning_fixture(arm,name,g,base)
                active = name,g["length_m"]
                observed_fixture = position_fixture(arm,name,g["pose"])
            move(arm,np.asarray(start[:3]),start[3:])
            measured_start = at(start)
            initial = snapshot(pick,c/"initial.npz",start[:3],old_stamp)
            old_stamp = initial["matched_ns"]
            row = dict(profile=profile,status="measured_initial", initial=initial, actual_start=measured_start,
                       physical_fixture=observed_fixture, options={})
            for name in job["order"]:
                target = c/name
                target.mkdir()
                result = sample_branch(arm,pick,fixture,menu[name],base,target,initial,at)
                save(target/"option.json",result)
                row["options"][name] = str(target/"option.json")
                print(json.dumps(dict(tree=job["tree"], profile=profile, view=name, status=result["status"],
                                      t=result.get("elapsed_s"), error=result.get("error"))), flush=True)
                if result["status"]=="lost_common_pose":
                    save(c/"case.json",row)
                    raise RuntimeError("No further branch can start at the registered wrist pose")
            save(c/"case.json",row)
            if active:
                name, length = active
                stow = list(STASH)
                stow[1] = FIX_LENGTHS.index(length)
                position_fixture(arm,name,stow)
                planning_fixture(arm,name,None,base)
                active = None
        save(out/"completed.json",dict(tree=job["tree"], physical_can=False, closure_commands=0))
    finally:
        arm.destroy_subscription(pick.overview_sub)
        if pick.overview_depth_sub is not None:
            arm.destroy_subscription(pick.overview_depth_sub)
        arm.parking_fixture(False)


def worker(cfg, ident, out):
    import rclpy
    from full_local import prepare, start_stack
    from .contact_trial import ContactHarvester, add_validation_group
    from .orchard_same_pose_branch_probe import stash_fixtures
    from .stem_view_trial import light_private_world

    cat = read(Path(cfg["catalogue"]))
    require_hashes(cat["fingerprints"])
    job, = [j for j in cfg["jobs"] if j["id"]==ident]
    out.mkdir()
    scene = out/"scene"
    chain = dict(weights=cfg["chain"], order="learned", budget=14, ik_sec=.32, plan_sec=.75,
                 overview_first=True, ik_priority=True)
    manifest = prepare(Path(cat["source"]),scene,True,job["park"],True,
                       paper_sites=[job["site"]],paper_chain=chain,wood_cache=Path(cat["wood_cache"]))
    model, = manifest["pickup_stops"][0]["target_models"]
    light_private_world(scene/"world.sdf",model,job)
    stash_fixtures(scene/"world.sdf")
    add_validation_group(scene/"rdk/arm_moveit.yaml")
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    rclpy.init()
    try:
        with ExitStack() as stack:
            start_stack(stack,scene,out,True)
            arm = ContactHarvester(scene/"rdk",out)
            try:
                acquire(arm,manifest,cat,job,out)
            finally:
                arm.destroy_node()
    finally:
        rclpy.try_shutdown()


def record(root, cfg, limit):
    ledger = root/"attempts"
    ledger.mkdir(exist_ok=True)
    items = [j for j in cfg["jobs"] if not (ledger/(j["id"]+".json")).exists()]
    with simulation_slot():
        for job in items[:limit]:
            out = root/job["id"]
            cmd = [sys.executable,"-m",__spec__.name,"worker","--root",str(root),"--job",job["id"],
                   "--output",str(out)]
            log = out.with_suffix(".log")
            with log.open("x") as stream:
                proc = subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,check=False,
                    cwd=EXPERIMENT.parents[1],env=dict(os.environ,ROS_LOG_DIR=str(root/"ros")))
            cases = sorted(out.glob("*/case.json"))
            choices = sorted(out.glob("*/*/option.json"))
            receipt = fingerprints(f for f in [*cases,*choices,log,out/"setup.json",out/"completed.json",
                                                out/"scene/world.sdf"] if f.is_file())
            save(ledger/(job["id"]+".json"),dict(job=job,code=proc.returncode,cases=list(map(str,cases)),
                                                inputs=receipt,argv=cmd))
            print(json.dumps(dict(job=job["id"], exit=proc.returncode, saved_choices=len(choices))), flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","record","worker"))
    for k in ("root","prior","independent","output"):
        p.add_argument("--"+k,required=k=="root",type=lambda s:Path(s).resolve())
    p.add_argument("--job")
    p.add_argument("--limit",type=int)
    a = p.parse_args()
    if a.command=="freeze":
        freeze(a.prior,a.independent,a.root)
    else:
        isolated()
        plan = read(a.root/"protocol.json")
        if plan["schema"]!=SCHEMA:
            raise ValueError("Use the original no-closure acquisition protocol")
        require_hashes(plan["inputs"])
        if a.command=="worker":
            worker(plan,a.job,a.output)
        else:
            record(a.root,plan,a.limit)
