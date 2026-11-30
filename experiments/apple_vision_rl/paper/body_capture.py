"""Pair simulated onboard RGB-D views with and without the stowed vehicle rendered."""

import argparse
from collections import Counter
import copy
import fcntl
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from scipy.spatial.transform import Rotation

from orchard_data import PAPER_OVERVIEW_POSE
from parked_scene import FINGERS, JOINTS, OPENING, STOW, words
from simulate import gazebo
from task_vla_wire import OVERVIEW_FOV, mount_overview
from .catalog import file_hash
from .chain_features import bake_observation
from .chain_learning import BODY_SCHEMA, REPEAT_SCHEMA
from .collect import read, save
from .survey import HEIGHT, MODEL, WIDTH, Probe, survey_scene


def urdf_link_frames(root):
    positions = dict(zip([*JOINTS, *FINGERS], [*STOW, OPENING, OPENING], strict=True))
    frames = {"base_link": (np.zeros(3), Rotation.identity())}
    pending = list(root.findall("joint"))
    while pending:
        remainder = []
        for joint in pending:
            parent = joint.find("parent").get("link")
            child = joint.find("child").get("link")
            if parent not in frames:
                remainder.append(joint)
                continue
            if child in frames:
                raise ValueError("URDF does not describe a single rooted robot tree")
            transform = joint.find("origin")
            pos = np.fromstring(transform.get("xyz", "0 0 0"), sep=" ")
            rot = Rotation.from_euler("xyz", np.fromstring(transform.get("rpy", "0 0 0"), sep=" "))
            kind = joint.get("type")
            if kind not in ("revolute", "continuous", "prismatic", "fixed"):
                raise ValueError(f"Unsupported joint type: {kind}")
            val = positions.get(joint.get("name"), 0.)
            if kind != "fixed" and val:
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                if not abs(np.linalg.norm(axis)-1.) < 1e-4:
                    raise ValueError("Invalid URDF joint axis")
                if kind == "prismatic":
                    pos += rot.apply(axis*val)
                else:
                    rot *= Rotation.from_rotvec(axis*val)
            anchor, direction = frames[parent]
            frames[child] = anchor+direction.apply(pos), direction*rot
        if len(remainder) == len(pending):
            raise ValueError("URDF joints disconnected from base_link")
        pending = remainder
    return frames


def render_scene(source, world_file, with_body):
    survey_scene(source, world_file)
    tree = ET.parse(world_file)
    link = tree.find(f"./world/model[@name='{MODEL}']/link")
    link.remove(link.find("sensor"))
    mount_overview(link, PAPER_OVERVIEW_POSE, depth=True)
    sensor = link.find("sensor")
    sensor.find("update_rate").text = "20"
    sensor.find("camera/image/width").text = str(WIDTH)
    sensor.find("camera/image/height").text = str(HEIGHT)
    sensor.find("plugin/ros/namespace").text = "/apple_paper_survey"
    sensor.find("plugin/camera_name").text = "probe"
    if with_body:
        transforms = urdf_link_frames(ET.parse(source / "vehicle.urdf").getroot())
        for vehicle_link in ET.parse(source / "vehicle.sdf").find("model").findall("link"):
            name = vehicle_link.get("name")
            if not vehicle_link.findall("visual"):
                continue
            origin, rotation = transforms[name]
            for visual in vehicle_link.findall("visual"):
                mesh = copy.deepcopy(visual)
                mesh.set("name", f"{name}_{mesh.get('name')}")
                pose = mesh.find("pose")
                if pose is None:
                    pose = ET.SubElement(mesh, "pose")
                    offset = np.zeros(6)
                else:
                    if pose.attrib:
                        raise ValueError("Expected a link-relative source visual pose")
                    offset = np.fromstring(pose.text, sep=" ")
                xyz = origin+rotation.apply(offset[:3])
                attitude = rotation*Rotation.from_euler("xyz", offset[3:])
                pose.text = words([*xyz, *attitude.as_euler("xyz")])
                link.append(mesh)
    tree.write(world_file, encoding="utf-8")


def observe(probe, job, target):
    base = job["base"]
    frame = probe.take(base[:3], base[3:])
    measured = frame.pop("camera_in_world")
    rot = Rotation.from_quat(measured[3:])
    origin = np.asarray(PAPER_OVERVIEW_POSE[:3])
    view = Rotation.from_euler("xyz", PAPER_OVERVIEW_POSE[3:])
    camera = [*origin.tolist(), *view.as_quat().tolist()]
    fruit = np.asarray(target["socket_pose"][:3])+Rotation.from_euler("xyz", target["socket_pose"][3:]).apply([0, 0, -.032])
    fruit_in_base = rot.inv().apply(fruit-measured[:3])
    forward, left, up = view.inv().apply(fruit_in_base-origin)
    focal = WIDTH/(2*math.tan(OVERVIEW_FOV/2))
    uv = [-1, -1] if forward <= .04 else [round(WIDTH/2-focal*left/forward), round(HEIGHT/2-focal*up/forward)]
    frame.update(measured_base=measured, camera_in_base=camera, fov=OVERVIEW_FOV, target_uv=uv,
                 camera_in_world=[*(rot.apply(origin)+measured[:3]), *(rot*view).as_quat()])
    try:
        if not (7 <= uv[0] < WIDTH-7 and 7 <= uv[1] < HEIGHT-7):
            raise ValueError("Target outside the fixed mounted camera")
        point, _, _ = bake_observation(frame["rgb"], frame["depth_m"], uv, camera, OVERVIEW_FOV)
        error = math.dist(fruit_in_base, point)
        if error > .065:
            raise ValueError(f"Depth cue association error: {error:.4f} m")
        return frame, dict(usable=True, association_error_m=error)
    except ValueError as error:
        return frame, dict(usable=False, reason=str(error))


def run(args):
    catalog_path = args.catalog.resolve()
    cohort_path = args.protocol.resolve()
    catalogue, cohort = read(catalog_path), read(cohort_path)
    if cohort["schema"] != REPEAT_SCHEMA or cohort["method"] != "fixed_stowed_state" or cohort["catalog_sha256"] != file_hash(catalog_path):
        raise ValueError("Use the fixed stowed-state repeat cohort for this catalogue")
    for path, sha in catalogue["fingerprints"].items():
        if file_hash(Path(path)) != sha:
            raise ValueError(f"Orchard asset changed: {path}")
    jobs = [job for job in cohort["jobs"] if job["split"] in args.split]
    if not jobs:
        raise ValueError("No jobs in the requested fold")
    root = args.output.resolve()
    with (Path("/tmp") / f"orchard-rgbd-{os.getuid()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root.mkdir(parents=True, exist_ok=False)
        source = Path(catalogue["source"])
        configuration = dict(schema=BODY_SCHEMA, catalogue_sha256=file_hash(catalog_path), jobs=jobs,
                             repeat_protocol=str(cohort_path), repeat_protocol_sha256=file_hash(cohort_path),
                             camera_pose=list(PAPER_OVERVIEW_POSE), camera_fov=OVERVIEW_FOV,
                             variants=["bare", "body"], simulation_rmw=os.environ["RMW_IMPLEMENTATION"],
                             scope="Fixed simulated RGB-D poses; visuals only, no driving or grasp labels")
        save(root / "protocol.json", configuration)
        index, by_site = {}, {row["site"]: row for row in catalogue["sites"]}
        for variant in configuration["variants"]:
            folder = root / variant
            folder.mkdir()
            render_scene(source, folder / "world.sdf", variant == "body")
            outcomes = {}
            rclpy.init()
            probe = Probe()
            try:
                with gazebo(folder, folder / "gazebo.log") as (process, _):
                    probe.wait_for_simulator()
                    for job in jobs:
                        if process.poll() is not None:
                            raise RuntimeError("Camera simulation exited early")
                        try:
                            frame, status = observe(probe, job, by_site[job["site"]])
                        except TimeoutError as error:
                            outcomes[job["id"]] = dict(usable=False, reason=str(error))
                            continue
                        archive = folder / f"{job['id']}.npz"
                        np.savez_compressed(archive, **frame)
                        outcomes[job["id"]] = dict(**status, frame=archive.name, sha256=file_hash(archive))
            finally:
                probe.destroy_node()
                rclpy.try_shutdown()
                save(folder / "records.json", outcomes)
            index[variant] = outcomes
            print(variant, dict(Counter("usable" if r["usable"] else "unusable" for r in outcomes.values())), flush=True)
        matched = [job["id"] for job in jobs if all(index[v].get(job["id"], {}).get("usable") for v in index)]
        save(root / "summary.json", dict(stations=len(jobs), matched=matched, matched_count=len(matched)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("catalog", "protocol", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--split", action="append", choices=("train", "validation", "test_unseen_tree"), required=True)
    args = parser.parse_args()
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("95", "1"):
        parser.error("Use run_survey.sh body in its isolated loopback-only domain")
    run(args)


if __name__ == "__main__":
    main()
