"""Repeat the same orchard arm check at nominal and logged settled base poses."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np

from .arrival_error import COMPONENTS, factorized, residual
from .catalog import file_hash
from .joint_stations import read, save


SCHEMA = "orchard-settled-pose-replay-v1"


def only(events, name, **fields):
    result, = [e for e in events if e["event"] == name and all(e.get(k) == v for k, v in fields.items())]
    return result


def approved_pose(mission):
    events = mission["events"]
    chosen = only(events, "repark_authorized")
    row, = [r for r in only(events, "repark_proposals")["stations"] if r["target"] == chosen["target"]]
    return chosen, row["predicted_base"]


def logged_legs(run, trees):
    """Extract only completed checked commands followed by a stationary confirmation."""
    path, harvest = run / "mission.json", run / "harvest.json"
    mission = read(path)
    metadata, events = mission["manifest"], mission["events"]
    tree, = {trees[metadata[k]] for k in ("paper_target_site", "paper_context_site")}
    moved = [r for r in mission.get("navigation", ()) if r.get("method") == "checked_short_straight"
             and r.get("status") == "succeeded"]
    if not moved:
        return [], [path]
    views = [row for row in read(harvest)["events"] if row["event"] == "active_view_observed"]
    result = []
    for step in moved:
        phase = step["phase"]
        observed = only(events, "mobile_leg_observed", phase=phase)
        confirm = [event for event in events if event["event"] == "mobile_stationary_verified"
                   and event.get("sim_time", -1) >= observed["sim_time"]]
        if not confirm:
            continue
        if phase == "mobile_repark":
            chosen, command = approved_pose(mission)
            if chosen["target"] != observed["required_pose"]:
                raise ValueError("Confirmed pose does not belong to the authorized repark")
        else:
            index = int(phase.removeprefix("mobile_observe_"))-1
            pre = views[index]["measured_base"]
            command = [*observed["required_pose"][:2], *pre[2:]]
        result.append(dict(run=str(run), tree=tree, phase=phase, nominal=command, observed=observed["actual_pose"],
                           error=residual(command, observed["actual_pose"]), travel_m=observed["travel_displacement_m"],
                           distance_error_m=observed["position_error_m"], yaw_error_rad=observed["angle_error_rad"]))
    return result, [path, harvest]


def arms_case(run, trees):
    path, harvest_path = run / "mission.json", run / "harvest.json"
    world, mesh = run / "scene/world.sdf", run / "scene/rdk/arm_environment.json"
    mission, harvest = read(path), read(harvest_path)
    tree, = {trees[mission["manifest"][k]] for k in ("paper_target_site", "paper_context_site")}
    selected = only(harvest["events"], "vla_target_selected")
    pre = only(harvest["events"], "task_policy_step", action="PREGRASP")
    if not pre["accepted"] or pre["model"] != selected["model"]:
        raise ValueError("PREGRASP must use measured data from the locked fruit")
    raw = run / "whole_task/raw" / f"step_{pre['step']:02d}.npz"
    with np.load(raw, allow_pickle=False) as data:
        arrived = data["base_in_world"].tolist()
        joints = dict(zip(data["joint_names"].tolist(), data["joint_positions"].tolist(), strict=True))
    chosen, nominal = approved_pose(mission)
    reached = only(mission["events"], "mobile_leg_observed", phase="mobile_repark")
    if chosen["target"] != reached["required_pose"] or math.dist(reached["actual_pose"][:2], arrived[:2]) > .012:
        raise ValueError("Measured PREGRASP is not the settled repark pose")
    scene = ET.parse(world).getroot()
    stems = mission["manifest"]["fruit_socket_to_branch_m"]
    fruits = [dict(site=node.get("name"), socket_pose=list(map(float, node.findtext("pose").split())),
                   stem_m=stems[node.get("name")]) for node in scene.findall("world/model") if node.get("name") in stems]
    if len(fruits) != len(stems) or selected["model"] not in stems or not np.isfinite(list(joints.values())).all():
        raise ValueError("Archive missing measured robot state or its original orchard objects")
    return dict(id=run.name, run=str(run), tree=tree, target=selected["model"], site=selected["site"], mesh=str(mesh),
                fruit_geometry=fruits, joints=joints, direction=chosen["angle"], poses=factorized(nominal, arrived),
                error=residual(nominal, arrived)), [path, harvest_path, raw, world, mesh]


def freeze(args):
    catalogue = read(args.catalogue)
    trees = {r["site"]: r["tree"] for r in catalogue["sites"]}
    source = Path(catalogue["source"])
    robot, params = source / "vehicle.urdf", source / "rdk/arm_moveit.yaml"
    paths = [args.catalogue, robot, params, Path(__file__), Path(__file__).with_name("arrival_error.py"),
             Path(__file__).with_name("chain_oracle.py")]
    stops, studies = [], []
    if len(set(map(Path.resolve, args.calibration))) != len(args.calibration):
        raise ValueError("Duplicate measured short-leg archive")
    for run in args.calibration:
        rows, inputs = logged_legs(run.resolve(), trees)
        paths += inputs
        stops += rows
    for run in args.archive:
        row, inputs = arms_case(run.resolve(), trees)
        paths += inputs
        studies.append(row)
    if not stops or not studies or len(set(row["id"] for row in studies)) != len(studies):
        raise ValueError("Require distinct measured planning cases and short-leg records")
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", dict(schema=SCHEMA, stages=["approach", "loaded_retreat", "tray", "stow"],
         source=str(source), robot=str(robot), params=str(params), rounds=args.rounds, seed=712, ik_sec=.32, plan_sec=.75,
         components=COMPONENTS, short_legs=stops, cases=studies, inputs={str(p.resolve()): file_hash(p) for p in paths},
         scope="Known-case controlled replay. SDF fruit geometry; only the hypothetical base pose is changed within each case."))
    print(json.dumps(dict(accepted_short_legs=len(stops), trees=sorted({s["tree"] for s in stops}),
                          matched_cases=[c["id"] for c in studies])), flush=True)


def probe(args):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("98", "1"):
        raise RuntimeError("Use run_chain.sh settled in its private loopback ROS domain")
    import rclpy
    from agribot_hil_apple.arm_preflight import FINGERS, JOINTS
    from full_local import managed
    from .chain_oracle import ChainOracle, state

    root = args.output.resolve()
    path = root / "protocol.json"
    plan = read(path)
    if plan["schema"] != SCHEMA or any(file_hash(Path(p)) != sha for p, sha in plan["inputs"].items()):
        raise ValueError("Measured replay inputs changed after freezing")
    with (Path("/tmp") / f"orchard-chain-{os.getuid()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = root / "records"
        records.mkdir(exist_ok=True)
        if (root / "summary.json").exists():
            raise ValueError("Replay already finished")
        names = [node.get("name") for node in ET.parse(plan["robot"]).getroot().findall("joint") if node.get("type") != "fixed"]
        tag = f"move_group-{time.time_ns()}"
        rclpy.init()
        with ExitStack() as stack:
            stack.callback(rclpy.try_shutdown)
            stack.enter_context(managed(tag, [os.environ["APPLE_RL_MOVE_GROUP"], "--ros-args", "--params-file",
                                               plan["params"], "-p", "use_sim_time:=false"], root))
            oracle = ChainOracle(plan["ik_sec"], plan["plan_sec"], names)
            stack.callback(oracle.destroy_node)
            cases = {}
            for i, case in enumerate(plan["cases"]):
                mesh = read(Path(case["mesh"]))
                joints = [case["joints"][j] for j in JOINTS+FINGERS]
                records_for_case = []
                rng = np.random.default_rng([plan["seed"], i])
                for round_id in range(plan["rounds"]):
                    output = records / f"{case['id']}_{round_id:02d}.json"
                    if output.is_file():
                        records_for_case += read(output)["probes"]
                        rng.permutation(list(case["poses"]))
                        continue
                    rows = []
                    for mode in rng.permutation(list(case["poses"])):
                        oracle.start = state(joints)
                        oracle.configure(case["poses"][mode], mesh["vertices_in_world"], mesh["triangles"],
                                         case["fruit_geometry"], case["target"])
                        rows.append(dict(mode=str(mode), start_valid=oracle.start_valid, contacts=oracle.start_contacts,
                                         **oracle.check(*case["direction"])))
                    save(output, dict(case=case["id"], round=round_id, process=tag, probes=rows))
                    records_for_case += rows
                cases[case["id"]] = {mode: dict(rounds=plan["rounds"], passed=sum(r["labels"] == [1]*4 for r in records_for_case if r["mode"] == mode),
                    patterns=dict(Counter(str(r["labels"]) for r in records_for_case if r["mode"] == mode))) for mode in case["poses"]}
                print(json.dumps(dict(case=case["id"], results=cases[case["id"]])), flush=True)
        save(root / "summary.json", dict(protocol_sha256=file_hash(path), cases=cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="command", required=True)
    for command, fn in (("freeze", freeze), ("probe", probe)):
        sub = cmds.add_parser(command)
        sub.set_defaults(fn=fn)
        sub.add_argument("--output", required=True, type=Path)
        if command == "freeze":
            sub.add_argument("--catalogue", required=True, type=Path)
            sub.add_argument("--calibration", action="append", required=True, type=Path)
            sub.add_argument("--archive", action="append", required=True, type=Path)
            sub.add_argument("--rounds", type=int, default=6)
    args = parser.parse_args()
    if args.command == "freeze" and not 2 <= args.rounds <= 16:
        parser.error("Use 2 to 16 fixed-state repeated rounds")
    args.fn(args)


if __name__ == "__main__":
    main()
