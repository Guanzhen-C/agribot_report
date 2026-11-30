"""Measure repeated bounded planning outcomes with identical geometry and start state."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
import rclpy

from agribot_hil_apple.arm_preflight import FINGERS, JOINTS, STOW
from full_local import managed
from .catalog import file_hash
from .chain_collect import local_mesh, mesh_cache
from .chain_learning import REPEAT_SCHEMA
from .chain_oracle import STAGES, ChainOracle, state
from .collect import read, save


FOLDS = ("train", "validation", "test_unseen_tree")


def fixed_cases(protocol, parks_per_tree):
    counts = Counter()
    cases = []
    for job in protocol["jobs"]:
        key = (job["split"], job["tree"])
        if job["split"] not in FOLDS or counts[key] >= parks_per_tree:
            continue
        cases.append(job)
        counts[key] += 1
    return cases


def diagnostic_cases(evaluation, station):
    protocol = read(evaluation / "online_protocol.json")
    if protocol["schema"] != "paired-smolvla-live-v1":
        raise ValueError("Expected a frozen live comparison")
    frozen, = [job for job in protocol["jobs"] if job["id"] == station]
    cases = []
    for method in protocol["variants"]:
        record = read(evaluation / "records" / f"{station}_{method}.json")
        result, job = record["result"], record["job"]
        if record["method"] != method or job != frozen:
            raise ValueError("Live record does not match the frozen test station")
        harvest_path = Path(result["evidence"])
        episode = Path(result["episode"])
        if harvest_path.resolve() != (episode / "harvest.json").resolve():
            raise ValueError("Unexpected live evidence path")
        events = read(harvest_path)["events"]
        close, = [e for e in events if e["event"] == "task_policy_step" and e["action"] == "CLOSE"]
        verified, = [e for e in events if e["event"] == "chain_preclose_verified"]
        direction, = [e["angle"] for e in events if e["event"] == "chain_candidate_verified" and e["labels"] == [1]*4]
        raw = episode / "whole_task" / "raw" / f"step_{close['step']:02d}.npz"
        mesh = episode / "scene/rdk/arm_environment.json"
        manifest = read(episode / "scene/rdk/mission.json")
        if manifest["paper_target_site"] != job["site"] or not manifest["paper_chain"]:
            raise ValueError("Evidence is not a single native-fruit chain trial")
        with np.load(raw, allow_pickle=False) as data:
            positions = dict(zip(data["joint_names"].tolist(), data["joint_positions"].tolist(), strict=True))
            joints = [positions[name] for name in JOINTS+FINGERS]
            base = data["base_in_world"].tolist()
        if (len(base) != 7 or abs(np.linalg.norm(base[3:])-1.) > 1e-3 or
                not np.isfinite([*base, *joints]).all()):
            raise ValueError("Invalid measured closure state")
        cases.append(dict(id=method, site=job["site"], tree=job["tree"], split="diagnostic", base=base, joints=joints,
                          reference=verified["labels"], direction=direction, mesh=str(mesh.resolve()),
                          files={str(p.resolve()): file_hash(p) for p in (raw, mesh, harvest_path)},
                          ik_sec=manifest["paper_chain"]["ik_sec"], plan_sec=manifest["paper_chain"]["plan_sec"]))
    return cases


def configure(oracle, job, target, catalogue, cloud):
    if "mesh" in job:
        mesh = read(Path(job["mesh"]))
        oracle.configure(job["base"], mesh["vertices_in_world"], mesh["triangles"], [target], target["site"])
        return
    verts, triangles, socket_xyz = cloud
    part, faces = local_mesh(verts, triangles, job["base"][:2])
    mask = np.linalg.norm(socket_xyz-target["socket_pose"][:3], axis=1) < .31
    fruits = [item for item, nearby in zip(catalogue["sites"], mask, strict=True) if nearby]
    oracle.configure(job["base"], part, faces, fruits, target["site"])


def measure(oracle, job, angles, rounds, rng):
    raw = []
    if "joints" in job:
        measured = state(job["joints"])
        valid = oracle.valid(measured)
        if not valid.valid:
            contacts = [[c.contact_body_1, c.contact_body_2] for c in valid.contacts]
            return dict(probes=raw, reconstructed_close_valid=False, contacts=contacts)
        for iteration in range(rounds):
            raw.append(dict(round=iteration, order=0, angle=job["direction"], **oracle.check_current_grasp(measured)))
    else:
        for iteration in range(rounds):
            for order, j in enumerate(rng.permutation(len(angles))):
                raw.append(dict(round=iteration, order=order, angle=angles[j], **oracle.check(*angles[j])))
    return dict(probes=raw)


def run(args):
    catalog = args.catalog.resolve()
    catalogue = read(catalog)
    key = file_hash(catalog)
    for file, digest in catalogue["fingerprints"].items():
        if file_hash(Path(file)) != digest:
            raise RuntimeError(f"Orchard assets changed: {file}")
    source = Path(catalogue["source"])
    by_site = {row["site"]: row for row in catalogue["sites"]}
    if args.dataset:
        original_path = args.dataset.resolve() / "protocol.json"
        original = read(original_path)
        if original["catalog_sha256"] != key or original["stages"] != list(STAGES):
            raise ValueError("Source collection and catalogue are incompatible")
        cases = fixed_cases(original, args.parks_per_tree)
        angles = original["angles"]
        ik_sec, plan_sec = original["ik_sec"], original["plan_sec"]
        config = dict(dataset=str(args.dataset.resolve()), source_sha256=file_hash(original_path), method="fixed_stowed_state")
    else:
        cases = diagnostic_cases(args.evaluation.resolve(), args.station)
        angles = []
        ik_sec, = {case["ik_sec"] for case in cases}
        plan_sec, = {case["plan_sec"] for case in cases}
        config = dict(evaluation=str(args.evaluation.resolve()), station=args.station,
                      method="measured_preclose_joints_with_reconstructed_nominal_fruit")
    if not cases or any(job["site"] not in by_site or by_site[job["site"]]["tree"] != job["tree"] for job in cases):
        raise ValueError("Frozen cases do not match the orchard inventory")
    config.update(schema=REPEAT_SCHEMA, catalog_sha256=key, angles=angles, ik_sec=ik_sec, plan_sec=plan_sec,
                  jobs=cases, rounds=args.rounds, order_seed=args.order_seed)
    root = args.output.resolve()
    with (Path("/tmp") / f"orchard-chain-{os.getuid()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = root / "records"
        records.mkdir(exist_ok=True, parents=True)
        protocol = root / "protocol.json"
        if protocol.is_file():
            if read(protocol) != config:
                raise ValueError("Refusing to change a frozen repeat protocol")
        else:
            save(protocol, config)
        todo = [(i, job) for i, job in enumerate(cases) if (not args.split or job["split"] in args.split)
                and not (records / f"{job['id']}.json").exists()][:args.limit]
        if not todo:
            return
        cloud = None
        if args.dataset:
            cloud = (*mesh_cache(source, Path(catalogue["wood_cache"])),
                     np.array([row["socket_pose"][:3] for row in catalogue["sites"]]))
        robot = ET.parse(source / "vehicle.urdf").getroot()
        names = [node.get("name") for node in robot.findall("joint") if node.get("type") != "fixed"]
        tag = f"move_group-{time.time_ns()}"
        rclpy.init()
        with ExitStack() as stack:
            stack.callback(rclpy.try_shutdown)
            stack.enter_context(managed(tag, [os.environ["APPLE_RL_MOVE_GROUP"], "--ros-args",
                "--params-file", str(source / "rdk/arm_moveit.yaml"), "-p", "use_sim_time:=false"], root))
            oracle = ChainOracle(ik_sec, plan_sec, names)
            stack.callback(oracle.destroy_node)
            for i, job in todo:
                oracle.start = state(STOW)
                configure(oracle, job, by_site[job["site"]], catalogue, cloud)
                result = measure(oracle, job, angles, args.rounds, np.random.default_rng([args.order_seed, i]))
                save(records / f"{job['id']}.json", dict(**job, run=tag, start_valid=oracle.start_valid,
                                                           start_contacts=oracle.start_contacts, **result))
                counts = Counter(str(p["labels"]) for p in result["probes"])
                print(json.dumps(dict(id=job["id"], split=job["split"], counts=counts, probes=sum(counts.values()))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path)
    source.add_argument("--evaluation", type=Path)
    parser.add_argument("--station")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--parks-per-tree", type=int, default=2)
    parser.add_argument("--order-seed", type=int, default=3201)
    parser.add_argument("--split", action="append", choices=FOLDS, default=[])
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("98", "1"):
        parser.error("Use run_chain.sh repeat in its private loopback ROS domain")
    if (bool(args.station) != bool(args.evaluation) or args.evaluation and args.split or
            not 2 <= args.rounds <= 40 or not 1 <= args.parks_per_tree <= 8 or args.order_seed < 0 or
            args.limit is not None and args.limit < 1):
        parser.error("Invalid frozen repeat arguments")
    run(args)


if __name__ == "__main__":
    main()
