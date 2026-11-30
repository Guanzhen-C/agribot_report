"""A registered, phase-gated oblique-view bank in the private Gazebo orchard."""

import argparse
from collections import Counter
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
from .joint_stations import digest, read, save
from .orchard_phase_gate import trigger, VOTE_MARGIN
from .orchard_phase_probe import agree, MAX_SIM_NS, MAX_WALL_NS, MIN_SPACING_NS, RETRACTION_M
from .orchard_pregrasp_scores import evaluate, extract
from .stem_match_plan import comparable, pose_gap


SCHEMA = "orchard-checked-oblique-view-bank-v1"
SEED = 2026112147
MENU = ("stay", "retreat", "oblique_minus", "oblique_plus", "aimed_minus", "aimed_plus")
OFFSETS = (0., -.003, .003)
LATERAL_M = .012
PIVOT_M = .075
CAMERA_RESERVE_S = 2.9
DIAGNOSTIC = (258, 52, 116)
DEVELOPMENT = {"train": (18, 40, 97, 137, 216, 218, 227, 301), "calibration": (28, 119, 207)}
TRANSFER = {"central_leader": (10000, 10003, 10005), "open_v": (20001, 20003, 20008, 20011)}


def destinations(origin):
    """Rotation preserves the nominal tool-axis pivot, not the off-axis camera centre."""
    frame = Rotation.from_quat(origin[3:])
    goals = {"stay": list(origin), "retreat": [*(origin[:3]-frame.apply([0., 0., RETRACTION_M])), *origin[3:]]}
    for label, sign in (("minus", -1.), ("plus", 1.)):
        lateral = sign*LATERAL_M
        point = origin[:3]+frame.apply([0., lateral, -RETRACTION_M])
        theta = math.atan2(lateral, PIVOT_M+RETRACTION_M)
        aimed = frame*Rotation.from_rotvec([theta, 0., 0.])
        goals["oblique_"+label] = [*point, *origin[3:]]
        goals["aimed_"+label] = [*point, *aimed.as_quat()]
    return goals


def contexts(tree, offsets=OFFSETS):
    order = sorted(MENU, key=lambda a: digest(SEED, tree, "menu", a))
    ranked = sorted(offsets, key=lambda x: digest(SEED, tree, "offset", x))
    return [dict(index=i, jaw_offset_m=x, order=order[i:]+order[:i]) for i,x in enumerate(ranked)]


def freeze(dev, diagnostic, topology, root):
    d, n = dev/"protocol.json", diagnostic/"protocol.json"
    development, comparator = read(d), read(n)
    if any(development[k]!=comparator[k] for k in ("chain","adapter","catalogue")):
        raise ValueError("The two original sources must use the same native orchard and VLA")
    repo = Path(__file__).resolve().parents[1]
    code = [Path(__file__), *(repo/p for p in ("full_local.py", "task_vla_rollout.py", "task_vla_policy.py",
            "task_vla_wire.py", "vla_wire.py", "paper/approach_trial.py", "paper/orchard_phase_gate.py",
            "paper/orchard_phase_probe.py", "paper/orchard_pregrasp_scores.py", "paper/contact_trial.py"))]
    sources = fingerprints([d,n,Path(development["chain"]),Path(development["adapter"]),*code])
    sources |= development["inputs"]|comparator["inputs"]
    parts = {"diagnostic": DIAGNOSTIC, **DEVELOPMENT, "transfer": sum(TRANSFER.values(), ())}
    roster = []

    def add(tree, selected, catalogue, fold, layout, proof, offsets=OFFSETS):
        cat = read(Path(catalogue))
        sources.update(fingerprints([Path(catalogue)]))
        sources.update(cat["fingerprints"])
        if not any(r["site"]==selected["site"] and r["tree"]==tree for r in cat["sites"]):
            raise ValueError("The registered station points to the wrong fruit")
        roster.append(dict(id=f"t{tree:05d}", tree=tree, site=selected["site"], park=selected["park"],
                           catalogue=catalogue, fold=fold, layout=layout, basis=str(proof),
                           contexts=contexts(tree,offsets)))

    for tree in DIAGNOSTIC:
        row, = [j for j in comparator["jobs"] if j["tree"]==tree]
        add(tree,row,comparator["catalogue"],"diagnostic","original",n,(0.,))
    for fold, trees in DEVELOPMENT.items():
        for tree in trees:
            row, = [j for j in development["jobs"] if j["tree"]==tree and j["fold"]==fold]
            add(tree,row,development["catalogue"],fold,"original",d)
    for layout, trees in TRANSFER.items():
        src = topology/"heldout_evaluation"/layout/"evaluation"
        path, nominations = src/"verified.json", src/"nominations.json"
        geom, nom = read(path), read(nominations)
        sources |= fingerprints([path,nominations])|geom["inputs"]|nom["inputs"]
        for tree in trees:
            key, proof = min(((key,r) for key,r in geom["parks"].items()
                              if r["tree"]==tree and r["nominal_joint"]),
                             key=lambda v: (not v[1]["robust_joint"], -v[1]["usable_views"], v[0]))
            nom_row, = [r for r in nom["rows"] if r["tree"]==tree]
            if nom_row["parks"][key]["park"]!=proof["park"]:
                raise ValueError("Camera and arm screening describe different parking poses")
            add(tree,proof,nom["catalogue"],"transfer",layout,path)
    if len({j["tree"] for j in roster})!=sum(map(len,parts.values())):
        raise ValueError("The tree partitions overlap")
    require_hashes(sources)
    jobs = roster[:len(DIAGNOSTIC)] + sorted(roster[len(DIAGNOSTIC):], key=lambda j:digest(SEED,"batch",j["tree"]))
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json", dict(schema=SCHEMA,seed=SEED,parts=parts,inputs=sources,jobs=jobs,
         chain=development["chain"],adapter=development["adapter"],menu=MENU,offsets=OFFSETS,
         axial_m=RETRACTION_M,lateral_m=LATERAL_M,tool_pivot_m=PIVOT_M,vote_margin=VOTE_MARGIN,
         max_sim_ns=MAX_SIM_NS,max_wall_ns=MAX_WALL_NS,camera_reserve_s=CAMERA_RESERVE_S,
         scope="Stationary native pregrasp only. Diagnostic trees are known cases. Transfer trees were "
         "selected from prior parking/arm screening without native action scores. Each probe has its "
         "own budget; observing multiple choices here does not authorize them in a single runtime recovery."))
    print(json.dumps(dict(parts=parts,contexts=sum(len(j["contexts"]) for j in jobs))),flush=True)


def trajectory_record(path):
    return dict(joints=list(path.joint_names),
                points=[dict(q=list(p.positions), ns=p.time_from_start.sec*10**9+p.time_from_start.nanosec)
                        for p in path.points])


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
        raise RuntimeError("The observation no longer refers to the registered fruit")
    state = arm.wait_observation()
    base, socket0 = state["base_in_world"], socket(state,model)
    stamp = (-1,-1)
    signed = {}
    lateral = Rotation.from_quat(pick.q).apply([0.,1.,0.])

    def clock():
        return arm.get_clock().now().nanoseconds

    def current():
        t = arm.fk()
        return [*xyz(t.position),*quaternion(t.orientation)]

    def at(goal):
        scene = arm.wait_observation()
        actual = current()
        if (not arm.parking_engaged or not comparable(actual,scene["base_in_world"],goal,base) or
                math.dist(socket(scene,model),socket0)>.001 or
                max(abs(s-1.)*OPEN_M for s in arm.opening())>.0004):
            raise RuntimeError("The checked joint, parked base, target or open jaw state drifted")
        return actual

    def move(route, initial, goal):
        if not matching_state(initial,arm.state()):
            raise RuntimeError("The certified leg no longer starts at the measured joints")
        arm.execute(route)
        return at(goal)

    def sample(folder, label, expected, lower=-1):
        nonlocal stamp
        after = tuple(max(t+MIN_SPACING_NS-1,lower) for t in stamp)
        obs = snapshot(pick,folder/(label+".npz"),expected[:3],after)
        stamp = tuple(obs["matched_ns"])
        at(expected)
        raw = obs|dict(phase="pregrasp",socket_world=socket(arm.wait_observation(),model))
        return raw,extract(raw,expected,ledger,signed)

    def measure_option(folder, name, goal, origin):
        record = dict(status="unplanned",goal=goal,eligible=False)
        at(origin)
        t0, w0 = clock(), time.monotonic_ns()
        record["begin_ns"] = t0
        try:
            pair = None
            reserve = CAMERA_RESERVE_S
            if name!="stay":
                initial = arm.state()
                outward = arm.cartesian(initial,pose(goal[:3],goal[3:]))
                middle = finish_state(outward,initial)
                inward = arm.cartesian(middle,pose(origin[:3],origin[3:]))
                pair = (outward,initial,inward,middle)
                reserve += plan_duration(outward)+plan_duration(inward)
                record["planned_legs"] = [trajectory_record(p) for p in (outward,inward)]
            record["reserved_s"] = reserve
        except (RuntimeError,TimeoutError,ValueError) as error:
            record.update(status="planner_veto",error=str(error))
            return record
        if clock()-t0+math.ceil(reserve*1e9)>MAX_SIM_NS or time.monotonic_ns()-w0>=MAX_WALL_NS:
            record["status"] = "reserve_veto"
            return record
        record["status"] = "incomplete"
        try:
            if pair:
                record["actual_out_tcp"] = move(pair[0],pair[1],goal)
            at_view = clock()
            record["views"] = []
            record["votes"] = []
            for i in range(2):
                raw, frame = sample(folder,f"{name}_{i}",goal,at_view)
                record["views"].append(raw)
                record["votes"].append(evaluate(policy,frame))
            record["voted_advance"] = agree(record["votes"],VOTE_MARGIN)
        except (RuntimeError,TimeoutError,ValueError) as error:
            record["observation_error"] = str(error)
        finally:
            # After even an inference/camera failure, only the prechecked leg may restore the wrist.
            try:
                if pair and "actual_out_tcp" in record:
                    move(pair[2],pair[3],origin)
                record["return_tcp"] = at(origin)
            except (RuntimeError,TimeoutError,ValueError) as error:
                record.update(status="not_restored",error=str(error))
        if record["status"]!="not_restored":
            restored = clock()
            try:
                record["returned_frame"],_ = sample(folder,name+"_return",origin,restored)
            except (RuntimeError,TimeoutError,ValueError) as error:
                record["return_frame_error"] = str(error)
        t1, w1 = clock(),time.monotonic_ns()
        record.update(end_ns=t1,wall_ns=w1-w0)
        if record["status"]=="not_restored":
            return record
        if "observation_error" in record or "return_frame_error" in record:
            record["status"] = "observation_veto"
        elif not 0<t1-t0<=MAX_SIM_NS or not 0<w1-w0<=MAX_WALL_NS:
            record["status"] = "deadline_veto"
        else:
            record.update(status="measured",eligible=True)
        return record

    for c in job["contexts"]:
        folder = out/f"context_{c['index']:02d}"
        folder.mkdir()
        origin = np.r_[pick.target+c["jaw_offset_m"]*lateral,pick.q]
        goals = destinations(origin)
        ledger = dict(context=c,body=base,socket_world=socket0,model=model,origin=origin.tolist(),choices={},
                      status="context_veto")
        try:
            if pose_gap(current(),origin)[0]>.001:
                start = arm.state()
                move(arm.cartesian(start,pose(origin[:3],origin[3:])),start,origin)
            at(origin)
            if not pick.paper_chain.checks.valid(arm.state()).valid:
                raise RuntimeError("The original pose is not collision-clear")
            ledger["initial"],frame = sample(folder,"initial",origin,clock())
            ledger["first"] = evaluate(policy,frame)
            ledger["trigger"] = trigger(ledger["first"]["action"],ledger["first"]["margin"])
            ledger["status"] = "not_triggered"
            if ledger["trigger"]:
                ledger["status"] = "triggered"
                for name in c["order"]:
                    result = measure_option(folder,name,goals[name],origin)
                    ledger["choices"][name] = result
                    if result["status"]=="not_restored":
                        raise RuntimeError("The arm did not recover the registered origin")
        except (RuntimeError,TimeoutError,ValueError) as error:
            ledger["error"] = str(error)
        save(folder/"record.json",ledger)
        arm.event("oblique_view_context", index=c["index"], status=ledger["status"],
                  trigger=ledger.get("trigger"), choices={k:v["status"] for k,v in ledger["choices"].items()})
        if "error" in ledger:
            # Do not claim a fresh paired context after losing the common starting state.
            break
    return signed


def run(root, ident):
    import rclpy
    from full_local import prepare, start_stack
    from task_vla_rollout import WholePick
    from task_vla_wire import Action
    from vla_wire import connect_vla
    from .contact_protocol import OPEN_M
    from .contact_trial import add_validation_group, ContactHarvester

    if (os.environ.get("ROS_LOCALHOST_ONLY"), os.environ.get("ROS_DOMAIN_ID"))!=("1","96"):
        raise RuntimeError("View-bank capture is allowed only on the private Gazebo stack")
    cfg = read(root/"protocol.json")
    if cfg["schema"]!=SCHEMA:
        raise ValueError("Use the locked oblique-view protocol")
    require_hashes(cfg["inputs"])
    job, = [j for j in cfg["jobs"] if j["id"]==ident]
    cat = read(Path(job["catalogue"]))
    out = root/ident
    out.mkdir(exist_ok=False)
    scene = out/"scene"
    chain = dict(weights=cfg["chain"], order="learned", budget=14, ik_sec=.32, plan_sec=.75,
                 overview_first=True, ik_priority=True)
    prepare(Path(cat["source"]),scene,True,job["park"],True,paper_sites=[job["site"]],
            paper_chain=chain,wood_cache=Path(cat["wood_cache"]))
    add_validation_group(scene/"rdk/arm_moveit.yaml")
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    rclpy.init()
    try:
        with ExitStack() as stack:
            policy = stack.enter_context(connect_vla(Path(cfg["adapter"]),out/"vla.log",whole_task=True))
            meta = policy.metadata
            if (not meta.get("supports_annotated_target") or not meta["min_margin"]==VOTE_MARGIN or
                    meta["adapter_sha256"]!=cfg["inputs"][cfg["adapter"]]):
                raise RuntimeError("The frozen action policy or original decision margin changed")
            start_stack(stack,scene,out,True)
            arm = ContactHarvester(scene/"rdk",out)
            try:
                base = arm.wait_observation()["base_in_world"]
                roll,pitch,yaw = Rotation.from_quat(base[3:]).as_euler("xyz")
                if (not np.isfinite(base).all() or math.dist(base[:2],job["park"][:2])>.06 or
                        abs(math.remainder(yaw-job["park"][2],math.tau))>.1 or max(abs(roll),abs(pitch))>.15):
                    raise RuntimeError("The private vehicle did not settle at the registered park")
                models = arm.candidates()
                if len(models)!=1 or len(models[0])!=1:
                    raise RuntimeError("Exactly one original orchard target must be registered")
                pick = WholePick(arm,models[0],"left",out/"no_demonstration")
                arm.parking_fixture(True)
                try:
                    arm.transit_hold(False)
                    arm.fingers(OPEN_M)
                    pick.execute(Action.PREGRASP)
                    signed = measure(arm,pick,policy,job,out)
                    save(out/"summary.json",dict(native=meta,frames=signed,harvest_executed=False,physical_can=False))
                finally:
                    arm.parking_fixture(False)
            except Exception as error:
                arm.event("oblique_view_failed",error=str(error))
                raise
            finally:
                arm.destroy_node()
    finally:
        rclpy.try_shutdown()


def batch(root, fold=None):
    from .collect import simulation_slot

    cfg = read(root/"protocol.json")
    require_hashes(cfg["inputs"])
    attempts = root/"attempts"
    attempts.mkdir(exist_ok=True)
    with simulation_slot():
        for job in cfg["jobs"]:
            if fold and job["fold"]!=fold:
                continue
            ident = job["id"]
            result = attempts/(ident+".json")
            if result.is_file():
                continue
            out, console = root/ident, root/(ident+".log")
            print(json.dumps(dict(tree=job["tree"],fold=job["fold"],stage="start")),flush=True)
            cmd = [sys.executable,"-m",__spec__.name,"run","--root",str(root),"--job",ident]
            with console.open("x",buffering=1) as log:
                rc = subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=False).returncode
            paths = sorted(out.glob("context_*/record.json"))
            summary = Counter(read(p)["status"] for p in paths)
            diagnostic = [console,out/"harvest.json",out/"scene/rdk/mission.json",out/"scene/world.sdf",
                          out/"summary.json",out/"arm_commands.jsonl",out/"vla.log",*paths]
            hashes = fingerprints([p for p in diagnostic if p.is_file()])
            if (out/"summary.json").is_file():
                hashes |= read(out/"summary.json")["frames"]
            save(result,dict(job=job,exit_code=rc,counts=summary,records=list(map(str,paths)),inputs=hashes))
            print(json.dumps(dict(tree=job["tree"],fold=job["fold"],exit=rc,counts=summary)),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze","batch","run"))
    for field in ("root","dev","diagnostic","topology"):
        parser.add_argument("--"+field,type=lambda s:Path(s).resolve(),required=field=="root")
    parser.add_argument("--job")
    parser.add_argument("--fold",choices=("diagnostic","train","calibration","transfer"))
    args = parser.parse_args()
    if args.action=="freeze" and all((args.dev,args.diagnostic,args.topology)):
        freeze(args.dev,args.diagnostic,args.topology,args.root)
    elif args.action=="batch":
        batch(args.root,args.fold)
    elif args.action=="run" and args.job:
        run(args.root,args.job)
    else:
        parser.error("Provide the registered source roots or an enrolled job")
