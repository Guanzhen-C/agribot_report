"""Compare two catalogue stops with stops screened by stowed clearance and short IK."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from scipy.spatial.transform import Rotation

from full_local import managed
from .catalog import file_hash, near_pose
from .chain_collect import mesh_cache
from .chain_oracle import SCREEN_IK_SEC, ChainOracle
from .chain_repeat import configure
from .collect import read, save


PROBE_ANGLES = ((0., -.2), (0., -.1), (0., -.4))


def candidate_pool(target, baseline):
    pool = [dict(base=job["base"], source="registered_catalogue_stop") for job in baseline]

    def parking(base):
        return [*base[:2], Rotation.from_quat(base[3:]).as_euler("xyz")[2]]

    for candidate in target["candidates"]:
        x, y, yaw = candidate["park"]
        if any(near_pose((x, y, yaw), parking(p["base"])) for p in pool):
            continue
        pool.append(dict(base=[x, y, baseline[0]["base"][2], *Rotation.from_euler("z", yaw).as_quat().tolist()],
                         source="additional_catalogue_stop"))
    return pool


def choose(checks, count):
    return sorted(range(len(checks)), key=lambda j: (-int(checks[j]["stowed_clear"]), -checks[j]["ik_hits"], j))[:count]


def do_screen(oracle, candidate, fruit, catalogue, cloud):
    start, calls = time.monotonic(), sum(oracle.calls.values())
    configure(oracle, candidate, fruit, catalogue, cloud)
    results = oracle.screen_approaches(PROBE_ANGLES)
    return dict(stowed_clear=oracle.start_valid, contacts=oracle.start_contacts, ik=results,
                ik_hits=sum(result["error"] is None for result in results),
                wall_sec=time.monotonic()-start, service_calls=sum(oracle.calls.values())-calls)


def sweep(oracle, candidate, fruit, catalogue, cloud, angles):
    configure(oracle, candidate, fruit, catalogue, cloud)
    return [dict(angle=angle, **oracle.check(*angle)) for angle in angles]


def run(args):
    catalog, original = args.catalog.resolve(), args.reference.resolve()
    catalogue, registered = read(catalog), read(original)
    if file_hash(catalog) != registered["catalog_sha256"]:
        raise ValueError("The catalogue differs from the registered comparison")
    for path, digest in catalogue["fingerprints"].items():
        if file_hash(Path(path)) != digest:
            raise ValueError(f"Changed orchard asset: {path}")
    by_site = {row["site"]: row for row in catalogue["sites"]}
    by_fruit = defaultdict(list)
    for job in registered["jobs"]:
        by_fruit[job["site"]].append(job)
    if not by_fruit or any(len(jobs) != 2 for jobs in by_fruit.values()):
        raise ValueError("Expected exactly two registered stops per fruit")
    pool = {site: candidate_pool(by_site[site], jobs) for site, jobs in by_fruit.items()}
    source = Path(catalogue["source"])
    reader = ET.parse(source / "vehicle.urdf")
    joints = [j.get("name") for j in reader.findall("./joint") if j.get("type") != "fixed"]
    angles = registered["angles"]
    with (Path("/tmp") / f"orchard-chain-{os.getuid()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        args.output.mkdir(parents=True, exist_ok=False)
        save(args.output / "protocol.json", dict(reference=str(original), reference_sha256=file_hash(original),
             catalogue_sha256=file_hash(catalog), pool=pool, final_angles=angles, final_poses_per_method=2,
             screening_angles=PROBE_ANGLES, screening_ik_sec=SCREEN_IK_SEC, final_ik_sec=registered["ik_sec"],
             final_plan_sec=registered["plan_sec"], purpose="post-test geometry diagnosis; not a new held-out test"))
        cloud = (*mesh_cache(source, Path(catalogue["wood_cache"])),
                 np.array([row["socket_pose"][:3] for row in catalogue["sites"]]))
        rclpy.init()
        with ExitStack() as stack:
            stack.callback(rclpy.try_shutdown)
            stack.enter_context(managed("move_group", [os.environ["APPLE_RL_MOVE_GROUP"], "--ros-args",
                "--params-file", str(source / "rdk/arm_moveit.yaml"), "-p", "use_sim_time:=false"], args.output))
            oracle = ChainOracle(registered["ik_sec"], registered["plan_sec"], joints)
            stack.callback(oracle.destroy_node)
            result = []
            for site, poses in pool.items():
                fruit = by_site[site]
                screens = [do_screen(oracle, p, fruit, catalogue, cloud) for p in poses]
                picks = dict(original=[0, 1], screened=choose(screens, 2))
                tested = {j: sweep(oracle, poses[j], fruit, catalogue, cloud, angles)
                          for j in sorted(set(picks["original"]+picks["screened"]))}
                verified = {name: sum(any(p["labels"] == [1]*4 for p in tested[j]) for j in ids)
                            for name, ids in picks.items()}
                row = dict(site=site, tree=fruit["tree"], screens=screens, picks=picks, checked=tested, verified=verified)
                save(args.output / f"{site}.json", row)
                result.append(row)
                print(json.dumps(dict(site=site, candidates=len(screens), picks=picks, verified=verified)), flush=True)
        save(args.output / "summary.json", dict(fruits=len(result), original_succeeded=sum(r["verified"]["original"] > 0 for r in result),
              screened_succeeded=sum(r["verified"]["screened"] > 0 for r in result),
              screen_service_calls=sum(c["service_calls"] for r in result for c in r["screens"]),
              screen_wall_sec=sum(c["wall_sec"] for r in result for c in r["screens"]),
              note="Both methods spend two full pose sweeps; screening has an additional measured scene/IK cost."))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("catalog", "reference", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    args = parser.parse_args()
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("98", "1"):
        parser.error("Use run_chain.sh screen in its private loopback ROS domain")
    run(args)


if __name__ == "__main__":
    main()
