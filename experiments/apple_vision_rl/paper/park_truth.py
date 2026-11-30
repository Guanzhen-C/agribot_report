"""Recreate a parked trial and record settled body, fruit and joint feedback before planning."""

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path

import numpy as np
import rclpy
from scipy.spatial.transform import Rotation

from agribot_hil_apple.arm_preflight import FINGERS, JOINTS
from full_local import TaskHarvester, prepare, start_stack
from .catalog import file_hash
from .collect import simulation_slot
from .joint_stations import read, save


SCHEMA = "orchard-native-park-measurements-v1"


def observed(arm, model):
    row = arm.wait_observation()
    fruit, = [f for f in row["fruits"] if f["model"] == model]
    return dict(stamp=row["stamp"], base_in_world=row["base_in_world"], base_speed=row["base_speed"],
                base_yaw_rate=row["base_yaw_rate"], target=fruit, joints=[arm.joints[n] for n in JOINTS+FINGERS])


def measure(cat, job, output, checks=None):
    output.mkdir(exist_ok=False)
    scene = output/"scene"
    cfg = prepare(Path(cat["source"]), scene, True, job["park"], True, wood_cache=Path(cat["wood_cache"]),
                  paper_sites=[job["site"]], paper_chain=checks)
    model, = cfg["pickup_stops"][0]["target_models"]
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    outcome = dict(job=job, target_model=model, physical_can=False, status="not_measured")
    rclpy.init()
    try:
        with ExitStack() as stack:
            start_stack(stack, scene, output, True)
            arm = TaskHarvester(scene/"rdk", output, None, 0., "left")
            stack.callback(arm.destroy_node)
            try:
                before = observed(arm, model)
                base = before["base_in_world"]
                roll, pitch, yaw = Rotation.from_quat(base[3:]).as_euler("xyz")
                if (not np.isfinite(base).all() or math.dist(base[:2], job["park"][:2]) > .06 or
                        abs(math.remainder(yaw-job["park"][2], math.tau)) > .10 or
                        abs(base[2]-cfg["spawn"][2]) > .25 or max(abs(roll), abs(pitch)) > .15):
                    raise RuntimeError("Did not reach the registered settled parking envelope")
                outcome["settled_before_fixture"] = before
                arm.parking_fixture(True)
                arm.transit_hold(False)
                arm.fingers(.0089)
                rows = [observed(arm, model) for _ in range(3)]
                if not all(a["stamp"] < b["stamp"] for a, b in zip(rows, rows[1:])):
                    raise ValueError("Native observation clock did not advance")
                outcome.update(status="measured", settled=rows, joint_names=JOINTS+FINGERS)
            except (RuntimeError, TimeoutError, ValueError) as error:
                outcome.update(reason=str(error))
            finally:
                if arm.parking_engaged:
                    arm.parking_fixture(False)
    finally:
        rclpy.try_shutdown()
    sources = (scene/"world.sdf", scene/"rdk/arm_environment.json", scene/"rdk/mission.json",
               output/"harvest.json", output/"arm_commands.jsonl")
    outcome["raw_context_hashes"] = {str(p): file_hash(p) for p in sources if p.is_file()}
    save(output/"observation.json", outcome)
    return outcome


def run(args):
    path = args.protocol.resolve()
    source = read(path)
    cat_path = Path(source["catalogue"])
    cat = read(cat_path)
    if any(file_hash(Path(p)) != sha for p, sha in cat["fingerprints"].items()):
        raise ValueError("Original orchard input changed")
    known = {item["site"]: item["tree"] for item in cat["sites"]}
    jobs = [j for j in source["jobs"] if j["split"] == "test" or j["id"] in args.also]
    if (not jobs or not set(args.also) <= {j["id"] for j in jobs} or
            any(known[j["site"]] != j["tree"] for j in jobs)):
        raise ValueError("Park replay is not keyed to the registered orchard study")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    config = dict(schema=SCHEMA, catalogue=str(cat_path.resolve()), source=str(path), jobs=jobs,
                  source_sha256=file_hash(path), catalogue_sha256=file_hash(cat_path),
                  scope="Recreated Gazebo start poses, not recorded poses from the earlier failed runs.")
    save(root/"protocol.json", config)
    with simulation_slot():
        for job in jobs:
            row = measure(cat, job, root/job["id"])
            angles = None if "settled" not in row else Rotation.from_quat(
                row["settled"][-1]["base_in_world"][3:]).as_euler("xyz", degrees=True).tolist()
            print(json.dumps(dict(id=job["id"], status=row["status"], reason=row.get("reason"),
                base=None if angles is None else row["settled"][-1]["base_in_world"][:3], angles_deg=angles)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--also", action="append", default=[])
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("96", "1"):
        parser.error("Use the loopback research launcher")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
