"""Replay complete orchard plans at flat and measured parking poses, at equal angle budgets."""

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
from scipy.spatial.transform import Rotation

from .catalog import file_hash
from .joint_stations import BASE_Z, read, save


SCHEMA = "orchard-measured-reach-replay-v1"
RISING = ((0., -.2), (0., .2), (0., .42), (0., .60), (-.35, .28), (.35, .28), (-.65, .34), (.65, .34),
          (-.9, .44), (.9, .44), (-1.2, .30), (1.2, .30), (-.45, .55), (.45, .55))


def flat_pose(base):
    yaw = Rotation.from_quat(base[3:]).as_euler("xyz")[2]
    return [*base[:2], BASE_Z, *Rotation.from_euler("z", yaw).as_quat().tolist()]


def scene_case(root, measured):
    scene = root/"scene"
    mesh = scene/"rdk/arm_environment.json"
    world, mission = scene/"world.sdf", read(scene/"rdk/mission.json")
    stems = mission["fruit_socket_to_branch_m"]
    for path, sha in measured["raw_context_hashes"].items():
        if file_hash(Path(path)) != sha:
            raise ValueError(f"Recreated native scene changed: {path}")
    state = measured["settled"][-1]
    selected = state["target"]
    models = []
    for node in ET.parse(world).getroot().findall("world/model"):
        name = node.get("name")
        if name not in stems:
            continue
        if name == selected["model"]:
            rot = Rotation.from_quat(selected["orientation_in_world"]).as_euler("xyz").tolist()
            placement = [*selected["socket_in_world"], *rot]
        else:
            placement = list(map(float, node.findtext("pose").split()))
        models.append(dict(site=name, socket_pose=placement, stem_m=stems[name]))
    if not any(row["site"] == selected["model"] for row in models):
        raise ValueError("Selected fruit missing from the exact recreated site")
    return dict(mesh=str(mesh), fruits=models, target=selected["model"], joints=state["joints"],
                observed=state["base_in_world"], fixed=flat_pose(state["base_in_world"]))


def diagnostic(oracle, angles):
    """Report whether a geometric IK return is actually rejected by the collision scene."""
    from agribot_hil_apple.harvest import pose
    from moveit_msgs.srv import GetPositionIK
    from .chain_oracle import frame_at_grasp, state
    from agribot_hil_apple.arm_preflight import JOINTS

    rows = []
    for az, el in angles:
        _, quat = frame_at_grasp(oracle.grasp, oracle.shoulder, oracle.stem, az, el)
        request = GetPositionIK.Request()
        ik = request.ik_request
        ik.group_name, ik.ik_link_name, ik.robot_state = "arm", "manipulator_tcp", oracle.start
        ik.pose_stamped.header.frame_id = "base_link"
        ik.pose_stamped.pose = pose(oracle.grasp, quat)
        ik.timeout.nanosec = round(1e9*oracle.ik_sec)
        ik.avoid_collisions = False
        reply = oracle.call("/compute_ik", GetPositionIK, request)
        contacts, valid = [], None
        if reply.error_code.val == 1:
            values = dict(zip(reply.solution.joint_state.name, reply.solution.joint_state.position, strict=True))
            candidate = state([values[name] for name in JOINTS]+list(oracle.start.joint_state.position[-2:]))
            result = oracle.valid(candidate)
            valid = bool(result.valid)
            contacts = sorted({tuple(sorted((c.contact_body_1, c.contact_body_2))) for c in result.contacts})
        rows.append(dict(angle=[az, el], geometric_code=reply.error_code.val, valid=valid, contacts=contacts))
    return rows


def comparison(args):
    import rclpy
    from full_local import managed
    from .chain_oracle import ChainOracle, state

    measurements = args.measurements.resolve()
    roster_path = measurements/"protocol.json"
    roster = read(roster_path)
    cat_path = Path(roster["catalogue"])
    cat = read(cat_path)
    angles = read(args.angles)["angles"]
    if len(angles) != len(RISING) or file_hash(cat_path) != roster["catalogue_sha256"]:
        raise ValueError("Use the original registered angle and orchard inputs")
    inputs = {str(p.resolve()): file_hash(p) for p in (roster_path, cat_path, args.angles, Path(__file__))}
    for p, sha in cat["fingerprints"].items():
        if file_hash(Path(p)) != sha:
            raise ValueError(f"Original runtime changed: {p}")
    cases = []
    for job in roster["jobs"]:
        arm = measurements/job["id"]
        item = arm/"observation.json"
        measured = read(item)
        inputs[str(item)] = file_hash(item)
        if measured["status"] != "measured" or measured["job"] != job:
            raise ValueError("Declared reconstructed station is missing valid feedback")
        cases.append(job | scene_case(arm, measured))
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    save(root/"protocol.json", dict(schema=SCHEMA, inputs=inputs, jobs=cases, native=angles, rising=RISING,
         scope="Controlled post-test planning replay at recreated measured positions, not new execution. No motion is sent."))
    source = Path(cat["source"])
    names = [j.get("name") for j in ET.parse(source/"vehicle.urdf").findall("joint") if j.get("type") != "fixed"]
    results = []
    with (Path("/tmp")/f"orchard-chain-{os.getuid()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rclpy.init()
        with ExitStack() as stack:
            stack.callback(rclpy.try_shutdown)
            stack.enter_context(managed("move_group", [os.environ["APPLE_RL_MOVE_GROUP"], "--ros-args", "--params-file",
                str(source/"rdk/arm_moveit.yaml"), "-p", "use_sim_time:=false"], root))
            oracle = ChainOracle(.32, .75, names)
            stack.callback(oracle.destroy_node)
            modes = (("flat_native", "fixed", angles), ("measured_native", "observed", angles),
                     ("measured_rising", "observed", RISING))
            for case in cases:
                cloud = read(Path(case["mesh"]))
                grouped, check = {}, []
                for name, spec, directions in modes:
                    start = time.monotonic()
                    oracle.start = state(case["joints"])
                    oracle.configure(case[spec], cloud["vertices_in_world"], cloud["triangles"], case["fruits"], case["target"])
                    outcomes = [dict(angle=[a, e], **oracle.check(a, e)) for a, e in directions]
                    grouped[name] = dict(outcomes=outcomes, start_valid=oracle.start_valid,
                        wall_sec=time.monotonic()-start, approach=sum(r["labels"][0] == 1 for r in outcomes),
                        full=sum(r["labels"] == [1]*4 for r in outcomes))
                if case["split"] == "test" and not grouped["measured_native"]["full"]:
                    check = diagnostic(oracle, ((0., -.2), (0., .2), (0., .42), (.65, .34), (-.65, .34)))
                row = dict(id=case["id"], tree=case["tree"], split=case["split"], modes=grouped, unchecked_diagnostic=check)
                save(root/f"{case['id']}.json", row)
                results.append(row)
                print(json.dumps(dict(id=row["id"], results={n: [s["approach"], s["full"]] for n, s in grouped.items()},
                       unchecked_ik=dict(Counter(str(r["geometric_code"]) for r in check)))), flush=True)
    counts = {split: {name: sum(row["modes"][name]["full"] > 0 for row in results if row["split"] == split)
                      for name in modes_dict} for split in ("test", "train", "calibration")
              for modes_dict in [results[0]["modes"]]}
    save(root/"summary.json", dict(sites=len(results), parks_with_full_plan=counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("measurements", "angles", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("98", "1"):
        parser.error("Use run_chain.sh pose_reach in its private loopback domain")
    comparison(parser.parse_args())


if __name__ == "__main__":
    main()
