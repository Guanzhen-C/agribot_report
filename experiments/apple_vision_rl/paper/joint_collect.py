"""Collect full-chain labels for the frozen arm-only and joint station proposals."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import rclpy

from full_local import managed
from .catalog import file_hash
from .chain_collect import ANGLES, mesh_cache
from .chain_oracle import ChainOracle
from .chain_repeat import configure
from .collect import read, save
from .joint_stations import SCHEMA
from .mobile_map import Grid
from .parking_screen import do_screen


METHODS = ("arm_only", "joint")
POSE_LIMIT = 2
IK_SEC, PLAN_SEC = .32, .75


def shortlist(pool, screens):
    viable = [index for index in pool if screens[index]["stowed_clear"]]
    return sorted(viable, key=lambda i: (-screens[i]["ik_hits"], pool.index(i)))[:POSE_LIMIT]


def one_pose(oracle, pose, item, catalogue, cloud, screened):
    configure(oracle, pose, item, catalogue, cloud)
    early = {tuple(row["angle"]) for row in screened["ik"] if row["error"] is None}
    order = sorted(ANGLES, key=lambda angle: angle not in early)
    records = []
    for angle in order:
        result = oracle.check(*angle)
        records.append(dict(angle=angle, **result))
        if result["labels"] == [1]*4:
            break
    return records


def assess(oracle, job, item, catalogue, cloud):
    poses = job["poses"]
    screens = [do_screen(oracle, pose, item, catalogue, cloud) for pose in poses]
    choices = {name: shortlist(job["probes"][name], screens) for name in METHODS}
    tested, outcomes = {}, {}
    for name, stops in choices.items():
        success, requests, counts = None, [], 0
        for j in stops:
            if j not in tested:
                tested[j] = one_pose(oracle, poses[j], item, catalogue, cloud, screens[j])
            records = tested[j]
            requests.append(j)
            counts += len(records)
            if records and records[-1]["labels"] == [1]*4:
                success = j
                break
        outcomes[name] = dict(pos=success, arm_plan=success is not None,
                              joint_plan=success is not None and poses[success]["route_clear"],
                              searched_poses=requests, full_chain_requests=counts,
                              cheap_pose_requests=len(job["probes"][name]))
    return dict(site=job["site"], tree=job["tree"], screens=screens, choices=choices, tested=tested, outcomes=outcomes)


def run(args):
    original = args.protocol.resolve()
    protocol = read(original)
    path = Path(protocol["catalog"])
    catalogue = read(path)
    if protocol["schema"] != SCHEMA or protocol["catalog_sha256"] != file_hash(path):
        raise ValueError("Unsupported or changed joint-station registration")
    for file, digest in catalogue["fingerprints"].items():
        if file_hash(Path(file)) != digest:
            raise ValueError(f"Orchard input changed: {file}")
    grid = Grid.read(Path(protocol["full_map"]))
    if (protocol["map_yaml_sha256"], protocol["map_image_sha256"]) != (file_hash(grid.path), file_hash(grid.image_path)):
        raise ValueError("Source map changed after the candidate poses were frozen")
    if (len({job["tree"] for job in protocol["jobs"]}) != len(protocol["jobs"]) or
            set(protocol["excluded_trees"]) & {job["tree"] for job in protocol["jobs"]} or
            any(len(job["probes"][name]) > protocol["max_cheap_per_method"]
                for job in protocol["jobs"] for name in METHODS)):
        raise ValueError("A tree or search-budget restriction was violated")
    source = Path(catalogue["source"])
    urdf = ET.parse(source / "vehicle.urdf").getroot()
    joints = [j.get("name") for j in urdf.findall("./joint") if j.get("type") != "fixed"]
    cloud = (*mesh_cache(source, Path(catalogue["wood_cache"])),
             np.array([row["socket_pose"][:3] for row in catalogue["sites"]]))
    inventory = {row["site"]: row for row in catalogue["sites"]}
    budget = dict(protocol=str(original), protocol_sha256=file_hash(original), shortlist_per_method=POSE_LIMIT,
                  max_angles_per_pose=len(ANGLES), ik_sec=IK_SEC, plan_sec=PLAN_SEC,
                  final_angles=[list(angle) for angle in ANGLES], live_count=args.live_count,
                  live_assignment="first qualifying trees in roster order; compare within the pre-screened population")
    with (Path("/tmp") / f"orchard-chain-{os.getuid()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.output.mkdir(parents=True, exist_ok=False)
        save(args.output / "arm_budget.json", budget)
        folder = args.output / "records"
        folder.mkdir()
        rows = []
        rclpy.init()
        with ExitStack() as stack:
            stack.callback(rclpy.try_shutdown)
            stack.enter_context(managed("move_group", [os.environ["APPLE_RL_MOVE_GROUP"], "--ros-args",
                "--params-file", str(source / "rdk/arm_moveit.yaml"), "-p", "use_sim_time:=false"], args.output))
            oracle = ChainOracle(IK_SEC, PLAN_SEC, joints)
            stack.callback(oracle.destroy_node)
            for job in protocol["jobs"]:
                item = inventory[job["site"]]
                if (item["tree"], item["socket_pose"]) != (job["tree"], job["socket_pose"]):
                    raise ValueError("Source fruit in the frozen protocol does not match the catalogue")
                row = assess(oracle, job, item, catalogue, cloud)
                save(folder / f"{job['site']}.json", row)
                rows.append(row)
                print(json.dumps(dict(site=job["site"], tree=job["tree"],
                     results={method: row["outcomes"][method]["joint_plan"] for method in METHODS})), flush=True)
        selected = []
        for job, row in zip(protocol["jobs"], rows, strict=True):
            chosen = row["outcomes"]["joint"]["pos"]
            if chosen is None or not row["outcomes"]["joint"]["joint_plan"]:
                continue
            pose = job["poses"][chosen]
            selected.append(dict(site=job["site"], tree=job["tree"], selected_pose=chosen,
                                 start=pose["start"], park=pose["park"], exit=pose["exit"],
                                 verified_angle=row["tested"][chosen][-1]["angle"],
                                 arm_record_sha256=file_hash(folder / f"{job['site']}.json")))
        save(args.output / "mobile_roster.json", budget | dict(catalog=str(path), full_map=str(grid.path),
             catalog_sha256=protocol["catalog_sha256"], eligible_trees=len(selected), selected=selected[:args.live_count],
             eligibility=[dict(site=row["site"], tree=row["tree"], joint_plan=row["outcomes"]["joint"]["joint_plan"]) for row in rows]))
        summary = dict(registered_trees=len(rows), ready_for_conditional_drive=len(selected),
                       methods={name: dict(arm_plan=sum(r["outcomes"][name]["arm_plan"] for r in rows),
                           joint_plan=sum(r["outcomes"][name]["joint_plan"] for r in rows),
                           full_chain_requests=sum(r["outcomes"][name]["full_chain_requests"] for r in rows),
                           cheap_pose_requests=sum(r["outcomes"][name]["cheap_pose_requests"] for r in rows)) for name in METHODS},
                       paired_joint_ready=dict(Counter("both" if base and joint else "arm_only" if base else
                          "joint_only" if joint else "neither" for base, joint in
                          [(r["outcomes"]["arm_only"]["joint_plan"], r["outcomes"]["joint"]["joint_plan"]) for r in rows])))
        save(args.output / "summary.json", summary)
        print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--live-count", type=int, default=5)
    args = parser.parse_args()
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("98", "1"):
        parser.error("Use run_chain.sh joint in its private loopback ROS domain")
    if not 1 <= args.live_count <= 12:
        parser.error("Invalid conditional driving cohort size")
    run(args)


if __name__ == "__main__":
    main()
