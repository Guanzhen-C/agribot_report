"""Screen compact transit postures on a frozen observation corridor, without moving hardware."""

import argparse
from contextlib import ExitStack
import fcntl
from itertools import product
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from scipy.spatial.transform import Rotation

from agribot_hil_apple.arm_preflight import JOINTS, STOW
from full_local import managed
from parked_scene import MountedArm, TCP
from .active_views import SCHEMA
from .catalog import file_hash
from .chain_collect import local_mesh, mesh_cache
from .chain_oracle import ChainOracle, NoPlan, state
from .collect import read, save
from .joint_stations import displacement


DISTANCE_M = .36
STRIP_SAMPLES = 8
TURNS = (-.55, 0., .55)
POINTS_PER_TURN = 4


def links(mount, angles):
    position, rotation, q = np.zeros(3), Rotation.identity(), iter(angles)
    centers = []
    for xyz, rpy, axis in mount.parts:
        position = position+rotation.apply(xyz)
        rotation = rotation*rpy
        if axis is not None:
            rotation = rotation*Rotation.from_rotvec(axis*next(q))
        centers.append(position)
    return np.array([*centers, position+rotation.apply(TCP)])


def form_library(mount):
    """Generate without any orchard test input or expected fruit identities."""
    initial = STOW[:len(JOINTS)]
    family = [dict(id="current", q=initial, top_link_center_m=float(links(mount, initial)[:, 2].max()))]
    for turn in TURNS:
        entries = []
        for shoulder, elbow, wrist in product((-.95, -.65, -.35, -.05, .25, .50),
                                               (1.15, 1.45, 1.75, 2.05, 2.35, 2.65), (-1.1, -.55, 0., .55, 1.1)):
            q = [turn, shoulder, elbow, 0., wrist, 0.]
            if not np.all((mount.lower+.03 <= q) & (q <= mount.upper-.03)):
                continue
            positions = links(mount, q)
            if (not np.all((-.18 <= positions[:, 0]) & (positions[:, 0] <= .63)) or
                    not np.all(abs(positions[:, 1]) <= .28) or not np.all(positions[3:, 2] >= .11)):
                continue
            top = float(positions[:, 2].max())
            if top > family[0]["top_link_center_m"]-.04:
                continue
            objective = top+.032*np.linalg.norm(np.asarray(q)-initial)+.08*abs(positions[-1, 1])
            entries.append((float(objective), q, top))
        picked = []
        for _, q, top in sorted(entries):
            if any(math.dist(old, q) < .37 for old in picked):
                continue
            family.append(dict(id="compact_%02d" % len(family), q=q, top_link_center_m=top))
            picked.append(q)
            if len(picked) == POINTS_PER_TURN:
                break
    if len(family) < 2:
        raise ValueError("No lower candidate within joint and chassis link-center bounds")
    return family


def assemble_tasks(protocol, live):
    plan = read(live / "plan.json")
    cases = {case["tree"]: case for case in protocol["cases"] if case["stratum"] == "full_stack_unseen"}
    tasks = []
    for job in plan["schedule"]:
        if job["method"] != "fixed_reference":
            continue
        directory = live / job["attempt_id"]
        raw = directory / "harvest.json"
        frames = [e for e in read(raw)["events"] if e["event"] == "active_view_observed"] if raw.exists() else []
        if frames:
            chosen, digest, initial = str(raw), file_hash(raw), frames[0]["measured_base"]
        else:
            chosen, digest, initial = None, None, cases[job["tree"]]["bases"][0][0]
        tasks.append(dict(tree=job["tree"], initial=initial, live_pose_source=chosen, live_pose_sha256=digest))
    return tasks


def experiment(args):
    protocol = read(args.protocol)
    if protocol["schema"] != SCHEMA:
        raise ValueError("Use the registered orchard observation strips")
    catalog = read(Path(protocol["catalogue"]))
    source = Path(catalog["source"])
    robot = ET.parse(source / "vehicle.urdf").getroot()
    names = [j.get("name") for j in robot.findall("joint") if j.get("type") != "fixed"]
    family = form_library(MountedArm(robot))
    tasks = assemble_tasks(protocol, args.live)
    verts, faces = mesh_cache(source, Path(catalog["wood_cache"]))
    positions = np.array([fruit["socket_pose"][:3] for fruit in catalog["sites"]])
    checks = {entry["id"]: state([*entry["q"], *STOW[-2:]]) for entry in family}
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", dict(source=str(args.protocol.resolve()), source_sha256=file_hash(args.protocol),
         model_sha256=file_hash(source / "vehicle.urdf"), tasks=tasks, library=family,
         distance_m=DISTANCE_M, sample_count=STRIP_SAMPLES, scope="Fixed measured or nominal base with constant attitude per strip; not actual driving"))
    result = []
    with (Path("/tmp") / f"orchard-chain-{os.getuid()}.lock").open("a") as slot, ExitStack() as stack:
        fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rclpy.init()
        stack.callback(rclpy.try_shutdown)
        stack.enter_context(managed("move_group", [os.environ["APPLE_RL_MOVE_GROUP"], "--ros-args", "--params-file",
                                   str(source / "rdk/arm_moveit.yaml"), "-p", "use_sim_time:=false"], args.output))
        oracle = ChainOracle(.32, .75, names)
        stack.callback(oracle.destroy_node)
        for task in tasks:
            base = task["initial"]
            yaw = float(Rotation.from_quat(base[3:]).as_euler("xyz")[2])
            xy_yaw = [*base[:2], yaw]
            local, triangles = local_mesh(verts, faces, base[:2])
            nearby = np.linalg.norm(positions[:, :2]-base[:2], axis=1) < 1.3
            items = [f for f, keep in zip(catalog["sites"], nearby, strict=True) if keep]
            samples = []

            def configure(value):
                x, y, _ = displacement(xy_yaw, value)
                oracle.configure([x, y, *base[2:]], local, triangles, items, None)

            for distance in np.linspace(0., DISTANCE_M, STRIP_SAMPLES):
                configure(float(distance))
                row = {}
                for key, joints in checks.items():
                    valid = oracle.valid(joints)
                    row[key] = dict(valid=valid.valid, contacts=[(c.contact_body_1, c.contact_body_2) for c in valid.contacts])
                samples.append(dict(distance_m=float(distance), **row))
            clear = [key for key in checks if all(sample[key]["valid"] for sample in samples)]
            deployable, transitions = [], []
            if samples[0]["current"]["valid"]:
                configure(0.)
                for key in clear:
                    if key == "current":
                        continue
                    try:
                        motion = oracle.trajectory(checks["current"], checks[key])
                    except NoPlan as error:
                        transitions.append(dict(key=key, planned=False, error=str(error)))
                    else:
                        transitions.append(dict(key=key, planned=True, points=len(motion.points)))
                        deployable.append(key)
            entry = task | dict(samples=samples, clearance=clear, planned_from_current=deployable, transitions=transitions)
            result.append(entry)
            save(args.output / f"tree_{entry['tree']}.json", entry)
            print(json.dumps(dict(tree=entry["tree"], current="current" in clear, compact_clear=len(set(clear)-{"current"}),
                                  compact_reachable=len(deployable))), flush=True)
    save(args.output / "summary.json", dict(trees=len(result), current_clear=sum("current" in row["clearance"] for row in result),
         alternate_clear=sum(bool(set(row["clearance"])-{"current"}) for row in result),
         alternate_reachable=sum(bool(row["planned_from_current"]) for row in result), rows=result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("protocol", "live", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("98", "1"):
        parser.error("Use run_chain.sh tuck with its private, joint-state-only graph")
    experiment(parser.parse_args())


if __name__ == "__main__":
    main()
