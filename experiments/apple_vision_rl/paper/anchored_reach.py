"""Preserve a fruit-frame approach direction when the arm mount pose changes."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .catalog import file_hash
from .joint_stations import read, save


def unit(v):
    length = np.linalg.norm(v)
    if not math.isfinite(length) or length < 1e-7:
        raise ValueError("Cannot determine a nondegenerate world approach")
    return v/length


def basis(grasp, shoulder, stem):
    axis = unit(np.asarray(stem))
    horizontal = np.asarray(grasp)-shoulder
    return unit(horizontal-np.dot(horizontal, axis)*axis), axis


def anchor_vector(base, grasp, shoulder, stem, azimuth, elevation):
    reference, axis = basis(grasp, shoulder, stem)
    direction = (math.cos(elevation)*Rotation.from_rotvec(axis*azimuth).apply(reference) +
                 math.sin(elevation)*axis)
    return Rotation.from_quat(base[3:]).apply(direction)


def transport_angle(vector, base, grasp, shoulder, stem):
    reference, axis = basis(grasp, shoulder, stem)
    target = unit(Rotation.from_quat(base[3:]).inv().apply(vector))
    height = float(np.clip(np.dot(target, axis), -1., 1.))
    horizontal = unit(target-height*axis)
    azimuth = math.atan2(np.dot(np.cross(reference, horizontal), axis), np.dot(reference, horizontal))
    return [azimuth, math.asin(height)]


@contextmanager
def planning_session(root, catalog):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("98", "1"):
        raise RuntimeError("The isolated research MoveIt launcher is required")
    for file, sha in catalog["fingerprints"].items():
        if file_hash(Path(file)) != sha:
            raise ValueError(f"Original orchard asset changed: {file}")
    import rclpy
    from full_local import managed
    from .chain_oracle import ChainOracle

    source = Path(catalog["source"])
    names = [j.get("name") for j in ET.parse(source/"vehicle.urdf").findall("joint") if j.get("type") != "fixed"]
    with (Path("/tmp")/f"orchard-chain-{os.getuid()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rclpy.init()
        with ExitStack() as stack:
            stack.callback(rclpy.try_shutdown)
            stack.enter_context(managed("move_group", [os.environ["APPLE_RL_MOVE_GROUP"], "--ros-args",
                "--params-file", str(source/"rdk/arm_moveit.yaml"), "-p", "use_sim_time:=false"], root))
            oracle = ChainOracle(.32, .75, names)
            stack.callback(oracle.destroy_node)
            yield oracle


def setup(oracle, case, base):
    from .chain_oracle import state

    mesh = read(Path(case["mesh"]))
    oracle.start = state(case["joints"])
    oracle.configure(base, mesh["vertices_in_world"], mesh["triangles"], case["fruits"], case["target"])


def run(args):
    plan_path = args.replay/"protocol.json"
    plan, catalog = read(plan_path), read(args.catalogue)
    if any(file_hash(Path(p)) != sha for p, sha in plan["inputs"].items()):
        raise ValueError("Measured replay inputs changed")
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output/"protocol.json", dict(replay=str(plan_path.resolve()), replay_sha256=file_hash(plan_path),
         catalogue=str(args.catalogue.resolve()), catalogue_sha256=file_hash(args.catalogue), repeats=3,
         scope="Same reconstructed world geometry. Only the reference-frame choice for its already verified approach differs."))
    rows = []
    with planning_session(args.output, catalog) as oracle:
        for case in plan["jobs"]:
            previous = read(args.replay/f"{case['id']}.json")
            angles = [r["angle"] for r in previous["modes"]["flat_native"]["outcomes"] if r["labels"] == [1]*4]
            for angle in angles:
                setup(oracle, case, case["fixed"])
                vector = anchor_vector(case["fixed"], oracle.grasp, oracle.shoulder, oracle.stem, *angle)
                setup(oracle, case, case["observed"])
                transported = transport_angle(vector, case["observed"], oracle.grasp, oracle.shoulder, oracle.stem)
                changed = math.remainder(transported[0]-angle[0], math.tau)
                results = {key: [] for key in ("original", "anchored")}
                for i in range(3):
                    order = list(results)[::(-1 if i % 2 else 1)]
                    for mode in order:
                        results[mode].append(oracle.check(*(transported if mode == "anchored" else angle)))
                row = dict(id=case["id"], tree=case["tree"], split=case["split"], park=case["park"],
                           angle=angle, transported=transported, azimuth_correction_deg=math.degrees(changed),
                           world_direction=vector.tolist(), trials=results,
                           passes={mode: sum(r["labels"] == [1]*4 for r in runs) for mode, runs in results.items()})
                rows.append(row)
                print(json.dumps({k: row[k] for k in ("id", "angle", "azimuth_correction_deg", "passes")}), flush=True)
    save(args.output/"summary.json", dict(results=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("replay", "catalogue", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
