"""Generate reproducible counterfactual RGB-D/MoveIt outcomes in a private ROS domain."""

import argparse
from collections import Counter
from contextlib import ExitStack
import fcntl
import math
import os
from pathlib import Path
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from scipy.spatial.transform import Rotation

from full_local import managed
from orchard_data import PAPER_OVERVIEW_POSE
from simulate import gazebo
from .catalog import file_hash, near_pose
from .chain_features import SCHEMA, bake_observation, candidate_features
from .chain_oracle import STAGES, ChainOracle
from .collect import read, save
from .survey import FOV, HEIGHT, WIDTH, Probe, survey_scene


ANGLES = ((0., -.2), (0., 0.), (0., -.4), (0., .2), (-.6, -.2), (.6, -.2),
          (0., -.1), (0., -.3), (-.6, 0.), (.6, 0.), (-1.2, -.2), (1.2, -.2), (-.3, -.2), (.3, -.2))
NOMINAL_Z = .045
PROBE_MOUNTS = (PAPER_OVERVIEW_POSE, (.09, -.24, .77, 0., .42, .36))
FOLDS = ("train", "validation", "test_unseen_tree")


def mesh_cache(source, cache):
    sdf = ET.parse(source / "world.sdf")
    wood = sdf.find(".//model[@name='orchard_geometry']/link/collision[@name='trunks_collision']")
    uri = urlsplit(wood.findtext("geometry/mesh/uri"))
    if uri.scheme != "file" or uri.netloc or wood.find("pose") is not None or wood.find("geometry/mesh/scale") is not None:
        raise ValueError("The orchard has a different wood collision transform")
    mesh = read(cache)
    if file_hash(Path(unquote(uri.path))) != mesh["source_sha256"]:
        raise RuntimeError("The wood cache does not belong to this orchard")
    return np.asarray(mesh["vertices_in_world"]), np.asarray(mesh["triangles"], dtype=int)


def local_mesh(vertices, triangles, xy):
    corners = vertices[triangles]
    selection = triangles[np.all(corners.max(axis=1) >= np.r_[np.asarray(xy)-1.45, -.25], axis=1) &
                          np.all(corners.min(axis=1) <= np.r_[np.asarray(xy)+1.45, 1.70], axis=1)]
    if not len(selection):
        raise ValueError("No wood faces near the configured research station")
    ids, indices = np.unique(selection, return_inverse=True)
    return vertices[ids], indices.reshape(-1, 3).tolist()


def development_jobs(paths, by_site):
    jobs = []
    for path in paths:
        trials = read(path)["events"]
        sites = [event["site"] for event in trials if event["event"] == "paper_target_preselected"]
        (site,) = sites
        (base,) = [event["base_in_world"] for event in trials if event["event"] == "paper_parking_observed"]
        rot = Rotation.from_quat(base[3:]).as_euler("xyz")
        for i, (dx, dy, dyaw) in enumerate(((0., 0., 0.), (-.10, -.05, .16), (.09, .04, -.15), (-.05, .10, -.22))):
            jobs.append(dict(id=f"{site}_measured{len(jobs):03d}", site=site, tree=by_site[site]["tree"],
                             split="development", base=[base[0]+dx, base[1]+dy, base[2],
                                 *Rotation.from_euler("xyz", rot+[0, 0, dyaw]).as_quat().tolist()],
                             pose_source="measured_base" if i == 0 else "perturbation_of_measured_base",
                             seed_run=str(path.resolve())))
    return jobs


def create_jobs(catalogue, per_split, poses_per_fruit, seed, known, excluded_trees=(), max_fruit_z=None, folds=FOLDS):
    sites = catalogue["sites"]
    by_site = {row["site"]: row for row in sites}
    jobs = development_jobs(known, by_site)
    excluded = {job["tree"] for job in jobs} | set(excluded_trees)
    rng = np.random.default_rng(seed)
    for split in folds:
        chosen = set()
        eligible = [row for row in sites if row["split"] == split and row["tree"] not in excluded and row["candidates"]
                    and (max_fruit_z is None or row["socket_pose"][2] <= max_fruit_z)]
        for index in rng.permutation(len(eligible)):
            row = eligible[index]
            if row["tree"] in chosen:
                continue
            parked = []
            for candidate in row["candidates"]:
                park = candidate["park"]
                if not any(near_pose(p, park) for p in parked):
                    parked.append(park)
            if len(parked) < poses_per_fruit:
                continue
            chosen.add(row["tree"])
            for i, (x, y, yaw) in enumerate(parked[:poses_per_fruit]):
                base = [x, y, NOMINAL_Z, *Rotation.from_euler("z", yaw).as_quat().tolist()]
                jobs.append(dict(id=f"{row['site']}_park{i:02d}", site=row["site"], tree=row["tree"], split=split,
                                 base=base, pose_source="nominal_catalogue_pose"))
            if len(chosen) >= per_split:
                break
    return jobs


def observe(probe, base, fruit, staging_camera=None):
    target_w = (np.asarray(fruit["socket_pose"][:3])+
                Rotation.from_euler("xyz", fruit["socket_pose"][3:]).apply([0, 0, -.032]))
    base_rot = Rotation.from_quat(base[3:])
    target = base_rot.inv().apply(target_w-base[:3])
    focal = WIDTH/(2*math.tan(FOV/2))
    rejected = []
    fixed = [([*mount[:3], *Rotation.from_euler("xyz", mount[3:]).as_quat().tolist()], "parked_overview")
             for mount in PROBE_MOUNTS]
    views = fixed + ([(staging_camera, "collision_checked_pregrasp_wrist")] if staging_camera is not None else [])
    for camera, source in views:
        view = Rotation.from_quat(camera[3:])
        x, y, z = view.inv().apply(target-camera[:3])
        if x <= .04:
            continue
        uv = [round(WIDTH/2-focal*y/x), round(HEIGHT/2-focal*z/x)]
        if not (7 <= uv[0] < WIDTH-7 and 7 <= uv[1] < HEIGHT-7):
            continue
        xyz = base_rot.apply(camera[:3])+base[:3]
        actual = probe.take(xyz.tolist(), (base_rot*view).as_quat().tolist())
        try:
            center, cloud, evidence = bake_observation(actual["rgb"], actual["depth_m"], uv, camera, FOV)
        except ValueError as error:
            rejected.append(str(error))
            continue
        association_error = math.dist(center, target)
        if association_error > .065:
            rejected.append(f"Projected target cue mismatches observed surface ({association_error:.3f} m)")
            continue
        metadata = dict(camera_in_base=camera, target_uv=uv, target_cue_source="projected annotation for supervised capture",
                        target_association_error_m=association_error, source=source+"_probe_without_rendered_arm")
        return (center, cloud, evidence), (actual | metadata), rejected
    return None, None, rejected or ["Target outside sampled probe views"]


def run(args):
    catalog = args.catalog.resolve()
    catalogue = read(catalog)
    for file, digest in catalogue["fingerprints"].items():
        if file_hash(Path(file)) != digest:
            raise RuntimeError(f"Input has changed: {file}")
    source = Path(catalogue["source"])
    root = args.output.resolve()
    root.mkdir(exist_ok=True, parents=True)
    protocol = root / "protocol.json"
    stages = list(STAGES)
    angles = [list(angle) for angle in ANGLES[:args.angles]]
    signature = file_hash(catalog)
    excluded, previous = set(), {}
    for prior in args.exclude_protocol:
        observed = read(prior)
        if observed["catalog_sha256"] != signature:
            raise ValueError("An excluded protocol does not correspond to this orchard catalogue")
        excluded.update(job["tree"] for job in observed["jobs"])
        previous[str(prior.resolve())] = file_hash(prior)
    settings = dict(catalog_sha256=signature, version=2, features=SCHEMA, stages=stages, angles=angles,
                    ik_sec=args.ik_sec, plan_sec=args.plan_sec, seed=args.seed, probe_mounts=[list(m) for m in PROBE_MOUNTS],
                    record_rgbd=not args.no_rgbd, jobs=create_jobs(catalogue, args.sites_per_split, args.parks,
                                          args.seed, args.measured, excluded, args.max_fruit_z, args.only_split or FOLDS))
    if args.only_split:
        settings["only_split"] = args.only_split
    if args.fixed_probe:
        settings["fixed_probe"] = True
    if previous or args.max_fruit_z is not None:
        settings.update(excluded_protocols=previous, max_fruit_socket_z_m=args.max_fruit_z)
    data = root / "records"
    data.mkdir(exist_ok=True)
    by_site = {row["site"]: row for row in catalogue["sites"]}
    annotations = np.array([row["socket_pose"][:3] for row in catalogue["sites"]])
    vertices, triangles = mesh_cache(source, Path(catalogue["wood_cache"]))
    with (Path("/tmp") / f"orchard-chain-{os.getuid()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if protocol.is_file():
            if read(protocol) != settings:
                raise ValueError("The frozen station/angle protocol does not match these arguments")
        else:
            save(protocol, settings)
        if args.freeze_only:
            print(f"Frozen {len(settings['jobs'])} stations; no planning or camera readout performed", flush=True)
            return
        todo = [job for job in settings["jobs"] if not (data / f"{job['id']}.json").is_file()]
        if args.limit is not None:
            todo = todo[:args.limit]
        if not todo:
            return
        config = str(source / "rdk/arm_moveit.yaml")
        rclpy.init()
        with ExitStack() as stack:
            stack.callback(rclpy.try_shutdown)
            stack.enter_context(managed("move_group", [os.environ["APPLE_RL_MOVE_GROUP"], "--ros-args",
                "--params-file", config, "-p", "use_sim_time:=false"], root))
            robot = ET.parse(source / "vehicle.urdf").getroot()
            joints = [joint.attrib["name"] for joint in robot.findall("joint") if joint.get("type") != "fixed"]
            oracle = ChainOracle(args.ik_sec, args.plan_sec, joints)
            stack.callback(oracle.destroy_node)
            if not args.no_rgbd:
                survey_scene(source, root / "world.sdf")
                stack.enter_context(gazebo(root, root / "gazebo.log"))
                probe = Probe()
                stack.callback(probe.destroy_node)
                probe.wait_for_simulator()
            for job in todo:
                target = by_site[job["site"]]
                base = job["base"]
                part, faces = local_mesh(vertices, triangles, base[:2])
                nearby = np.linalg.norm(annotations-target["socket_pose"][:3], axis=1) < .31
                context = [row for row, pick in zip(catalogue["sites"], nearby, strict=True) if pick]
                oracle.configure(base, part, faces, context, target["site"])
                candidates = [dict(angle=[azimuth, elevation], **oracle.check(azimuth, elevation))
                              for azimuth, elevation in angles]
                pregrasp = None if args.fixed_probe else next((c["details"]["staging_camera_in_base"] for c in candidates
                                                              if c["labels"][0] == 1), None)
                sensed, frame, rejects = observe(probe, base, target, pregrasp) if not args.no_rgbd else (None, None, [])
                up = Rotation.from_quat(base[3:]).inv().apply([0, 0, 1.])
                for candidate in candidates:
                    azimuth, elevation = candidate["angle"]
                    features, feature_error = None, None
                    if sensed is not None:
                        try:
                            features = candidate_features(*sensed, oracle.shoulder, up, azimuth, elevation).tolist()
                        except ValueError as error:
                            feature_error = str(error)
                    candidate.update(x=features, sensor_error=feature_error)
                if frame is not None:
                    path = data / f"{job['id']}.npz"
                    temp = path.with_suffix(".tmp.npz")
                    np.savez_compressed(temp, **frame)
                    temp.replace(path)
                row = dict(**job, rgbd=frame is not None, observation_source=(frame or {}).get("source"),
                           visibility_rejections=rejects, candidates=candidates)
                save(data / f"{job['id']}.json", row)
                counts = Counter(tuple(item["labels"]) for item in candidates)
                compact = {str(labels): n for labels, n in counts.items()}
                print(f"{job['id']} {job['split']} rgbd={row['rgbd']} {compact}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sites-per-split", type=int, default=6)
    parser.add_argument("--parks", type=int, default=3)
    parser.add_argument("--angles", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1120)
    parser.add_argument("--ik-sec", type=float, default=.18)
    parser.add_argument("--plan-sec", type=float, default=.55)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--measured", type=Path, nargs="*", default=[])
    parser.add_argument("--exclude-protocol", type=Path, action="append", default=[],
                        help="Exclude every tree from an earlier experimental cohort; repeatable")
    parser.add_argument("--max-fruit-z", type=float, help="Freeze a world-Z sampling band before labels are collected")
    parser.add_argument("--only-split", choices=FOLDS, action="append", help="Register only the declared fold(s)")
    parser.add_argument("--fixed-probe", action="store_true", help="Use fixed mounts only; never choose a view from a plan")
    parser.add_argument("--freeze-only", action="store_true", help="Register inputs and stop before collecting any outcomes")
    parser.add_argument("--no-rgbd", action="store_true")
    args = parser.parse_args()
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("98", "1"):
        parser.error("Use run_chain.sh in its private loopback ROS domain")
    if (not 0 < args.ik_sec < 1 or not .05 <= args.plan_sec <= 2. or not 1 <= args.angles <= len(ANGLES) or
            not 1 <= args.parks <= 8 or args.sites_per_split < 1 or args.limit is not None and args.limit < 1 or
            args.max_fruit_z is not None and not math.isfinite(args.max_fruit_z)):
        parser.error("Invalid chain solver budget or sample counts")
    run(args)


if __name__ == "__main__":
    main()
