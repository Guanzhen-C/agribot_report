"""Register a native orchard RGB-D cohort, and capture its mounted prompts."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
import math
import os
from pathlib import Path

import numpy as np
import rclpy
from scipy.spatial.transform import Rotation

from orchard_data import PAPER_OVERVIEW_POSE
from simulate import gazebo
from task_vla_wire import OVERVIEW_FOV
from . import wrist_view_data
from .active_views import observation_features
from .approach_capture import fingerprints, require_hashes
from .body_capture import observe, render_scene
from .catalog import file_hash, near_pose
from .fruit_target import LITE6_SHOULDER, RADIAL_APPLE_M, TargetDetector
from .joint_stations import HEIGHT_BAND, OFFSETS_X, OFFSETS_Y, WOOD_BAND, YAW_DEG, digest, footprint_rectangle, read, save, snap
from .mobile_map import Grid
from .park_reach_search import model_pose, wheel_offset
from .survey import HEIGHT, WIDTH, Probe
from .terrain_replay import registered_mesh
from .wrist_view_geometry import HYPOTHESES, depth_cue, gaze, qualified


SCHEMA = "prospective-native-wrist-observation-cohort-v1"
SEED = 2026112108
TRAIN, VALIDATION, SECONDARY_TEST = 52, 14, 18
MAX_PARKS = 5


def tree_groups(trees, seen):
    ordered = sorted(trees, key=lambda t: digest(SEED, "tree", t))
    strict = [t for t in ordered if t not in seen]
    known = [t for t in ordered if t in seen]
    if len(known) < TRAIN+VALIDATION+SECONDARY_TEST or not strict:
        raise ValueError("Registered orchard no longer has the required distinct trees")
    folds = [("holdout", "strict", t) for t in strict]
    folds.extend(("holdout", "secondary", t) for t in known[:SECONDARY_TEST])
    folds.extend(("validation", "fit", t) for t in known[SECONDARY_TEST:SECONDARY_TEST+VALIDATION])
    folds.extend(("train", "fit", t) for t in known[SECONDARY_TEST+VALIDATION:SECONDARY_TEST+VALIDATION+TRAIN])
    return folds


def center_in_base(site, base):
    center = np.asarray(site["socket_pose"][:3])-np.asarray([0., 0., RADIAL_APPLE_M])
    return Rotation.from_quat(base[3:]).inv().apply(center-base[:3])


def project(center, camera, fov, shape):
    height, width = shape
    forward, left, up = Rotation.from_quat(camera[3:]).inv().apply(np.asarray(center)-camera[:3])
    if forward <= .07:
        return None
    f = width/(2.*math.tan(fov/2.))
    return width/2.-f*left/forward, height/2.-f*up/forward, forward, f


def prompt_geometry(center):
    camera = [*PAPER_OVERVIEW_POSE[:3], *Rotation.from_euler("xyz", PAPER_OVERVIEW_POSE[3:]).as_quat()]
    projected = project(center, camera, OVERVIEW_FOV, (HEIGHT, WIDTH))
    if projected is None:
        return None
    u, v, forward, _ = projected
    if not (.18 <= forward <= .7 and 15 <= u < WIDTH-15 and 15 <= v < HEIGHT-15):
        return None
    try:
        for action in HYPOTHESES:
            gaze(center, np.asarray(LITE6_SHOULDER), action, 0.)
    except ValueError:
        return None
    return [u, v]


def visible_prompt(rgb, depth, camera, fov, center):
    """Label a visually plausible click, then infer a cue from the measured patch alone."""
    if depth.shape!=(HEIGHT, WIDTH) or rgb.shape!=(HEIGHT, WIDTH, 3):
        raise ValueError("Expected native mounted RGB-D dimensions")
    projected = project(center, camera, fov, depth.shape)
    if projected is None:
        return None
    u, v, forward, focal = projected
    r = .75*focal*RADIAL_APPLE_M/forward
    candidates = []
    for y in range(max(6,round(v-r)), min(HEIGHT-6,round(v+r)+1)):
        for x in range(max(6,round(u-r)), min(WIDTH-6,round(u+r)+1)):
            delta = (x-u)**2+(y-v)**2
            if delta > r*r:
                continue
            red, green, blue = rgb[y,x].astype(float)
            z = depth[y,x]
            if red>=8 and red>1.45*green+2 and red>1.25*blue+2 and abs(z-forward+.025)<.024:
                candidates.append((delta,x,y))
    if not candidates:
        return None
    registered = depth.repeat(2, axis=0).repeat(2, axis=1)
    for _, x, y in sorted(candidates):
        click = [2*x,2*y]
        try:
            cue = depth_cue(registered, camera, fov, click)
        except ValueError:
            continue
        if math.dist(cue,center)<=.045:
            return click,cue
    return None


def park_options(site):
    yield from (c["park"] for c in site["candidates"])
    tx, ty = site["socket_pose"][:2]
    for heading in (*YAW_DEG, 25, -25, 155, -155):
        yaw = math.radians(heading)
        cos, sin = math.cos(yaw), math.sin(yaw)
        for along in OFFSETS_X:
            for lateral in OFFSETS_Y:
                for side in (-lateral, lateral):
                    yield [tx-cos*along+sin*side, ty-sin*along-cos*side, yaw]


def proposals(tree, sites, grid, hull, ground, wheels, wheel, residues):
    options = sorted(((s,i,p) for s in sites for i,p in enumerate(park_options(s))),
                     key=lambda row: digest(SEED, "park", tree, row[0]["site"], row[1]))
    result, seen = [], set()
    for s, i, raw in options:
        pose = snap(raw, grid)
        key = (s["site"], *pose)
        if key in seen:
            continue
        seen.add(key)
        if any(s["site"]==r["site"] and near_pose(pose, r["park"]) for r in result):
            continue
        if not grid.covers_footprint(pose, hull):
            continue
        residual = residues[int(digest(SEED, "ground", s["site"], i), 16) % len(residues)]
        try:
            base = model_pose(ground, wheels, wheel, pose, residual)
        except ValueError:
            continue
        yaw = Rotation.from_quat(base[3:]).as_euler("xyz")[2]
        if not grid.covers_footprint([*base[:2],yaw], hull):
            continue
        uv = prompt_geometry(center_in_base(s, base))
        if uv is not None:
            result.append(dict(site=s["site"], park=pose, base=base, expected_pixel=uv, proposal_index=i))
            if len(result)==MAX_PARKS:
                break
    return result, len(seen)


def freeze(args):
    cat, det, hist, old, geometry, terrain = [read(p) for p in
        (args.catalogue, args.detector, args.prior_roster, args.prior_active, args.map_protocol, args.terrain)]
    cat_sha = file_hash(args.catalogue)
    if hist["inputs"].get(str(args.catalogue)) != cat_sha:
        raise ValueError("Prior holdout registration does not match this orchard")
    if any(sha != cat_sha for sha in (det["provenance"]["catalog_sha256"], geometry["catalog_sha256"],
                                       terrain["catalogue_sha256"], old["inputs"].get(str(args.catalogue)))):
        raise ValueError("Previous study inputs do not match this orchard")
    require_hashes(cat["fingerprints"])
    by_tree = defaultdict(list)
    for s in cat["sites"]:
        if s["site"].startswith("background_") and HEIGHT_BAND[0] <= s["socket_pose"][2] <= HEIGHT_BAND[1]:
            by_tree[s["tree"]].append(s)
    sources = {k:set(v) for k,v in hist["lineage"].items()}
    sources.update(detector_labels={t for fold in ("train", "validation") for r in det["scenes"][fold] for t in r["labelled_trees"]},
                   prior_geometry=set(geometry["excluded_trees"]) | {r["tree"] for r in geometry["frozen_roster"]},
                   prior_registered={r["tree"] for r in hist["trials"]},
                   prior_active={r["tree"] for r in old["cases"]})
    exposure = set().union(*sources.values())
    groups = tree_groups(by_tree, exposure)
    raster = Grid.read(Path(geometry["full_map"]))
    source = Path(cat["source"])
    require_hashes({str(raster.path):geometry["map_yaml_sha256"], str(raster.image_path):geometry["map_image_sha256"]})
    raster.verify_parent(Grid.read(source/"rdk/map.yaml"))
    wood = read(Path(cat["wood_cache"]))
    grid = replace(raster, pixels=raster.collision_projection(wood["vertices_in_world"], wood["triangles"], WOOD_BAND)[0])
    _, ground, wheels = registered_mesh(source/"world.sdf", source/"vehicle.sdf")
    hull = footprint_rectangle(geometry["footprint"], geometry["padding_m"])
    wheel = wheel_offset(source/"vehicle.sdf")
    residues = [terrain["calibration"], *terrain["perturbations"]]
    jobs = []
    for split, audit_group, tree in groups:
        parks, considered = proposals(tree, by_tree[tree], grid, hull, ground, wheels, wheel, residues)
        jobs.append(dict(tree=tree, split=split, audit_group=audit_group, proposals=parks, geometry_candidates_checked=considered))
    fit = args.detector.parent/"fit.json"
    if args.detector.parent != Path(old["detector"]) or file_hash(fit)!=old["detector_fit_sha256"]:
        raise ValueError("Frozen orchard detector differs from previous active observation")
    inputs = fingerprints([Path(__file__), args.catalogue, args.detector, args.prior_roster,
                           args.prior_active, args.map_protocol, args.terrain, fit,
                           Path(cat["wood_cache"]), raster.path, raster.image_path])
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output/"roster.json", dict(schema=SCHEMA, seed=SEED, catalogue=str(args.catalogue),
         detector=str(fit.parent), detector_fit_sha256=file_hash(fit), inputs=inputs, trials=jobs,
         exposure={k:sorted(v) for k,v in sources.items()}, eligible_trees=len(by_tree),
         scope="Tree groups and native parked proposals frozen before image collection. A failed prompt stays in the denominator."))
    print(json.dumps(dict(registered=Counter(r["audit_group"] for r in jobs),
                          geometry_ready=Counter(r["audit_group"] for r in jobs if r["proposals"]))), flush=True)


def capture_front(root):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("95","1"):
        raise RuntimeError("Use the isolated native probe renderer")
    roster = root/"roster.json"
    cfg = read(roster)
    if cfg["schema"]!=SCHEMA:
        raise ValueError("Unexpected native orchard registration")
    require_hashes(cfg["inputs"])
    cat = read(Path(cfg["catalogue"]))
    require_hashes(cat["fingerprints"])
    items = {s["site"]:s for s in cat["sites"]}
    frames, views = root/"front", root/"views"
    frames.mkdir()
    views.mkdir()
    render_scene(Path(cat["source"]), root/"world.sdf", with_body=True)
    detector = TargetDetector(Path(cfg["detector"]), "rgbd_counterfactual", cfg["detector_fit_sha256"])
    cases, skipped = [], []
    rclpy.init()
    probe = Probe()
    try:
        with gazebo(root, root/"front_gazebo.log") as (process, _), (root/"front_index.jsonl").open("x", buffering=1) as log:
            probe.wait_for_simulator()
            for job in cfg["trials"]:
                tree = job["tree"]
                group = dict(tree=tree, split=job["split"], audit_group=job["audit_group"])
                if process.poll() is not None:
                    raise RuntimeError("Gazebo exited while collecting mounted observations")
                for i, p in enumerate(job["proposals"]):
                    row = dict(**group, position_index=i, site=p["site"])
                    try:
                        frame, _ = observe(probe, p, items[p["site"]])
                    except (TimeoutError, RuntimeError) as error:
                        row["error"] = str(error)
                        log.write(json.dumps(row, allow_nan=False)+"\n")
                        continue
                    center = center_in_base(items[p["site"]], frame["measured_base"])
                    rgb, depth, camera, fov = (frame[k] for k in ("rgb", "depth_m", "camera_in_base", "fov"))
                    prompt = visible_prompt(rgb, depth, camera, fov, center)
                    options, probability = detector.predict(rgb, depth, camera, fov, LITE6_SHOULDER)
                    features = observation_features(depth, probability, options)
                    dest = frames/f"{tree:03d}_{i:02d}.npz"
                    np.savez_compressed(dest, **frame, probability=probability, features=features)
                    row.update(front_path=str(dest), front_sha256=file_hash(dest))
                    if prompt is not None:
                        pixel, cue = prompt
                        try:
                            for action in HYPOTHESES:
                                gaze(cue, np.asarray(LITE6_SHOULDER), action, 0.)
                        except ValueError:
                            row["reason"] = "Measured prompt does not support the registered action library"
                        else:
                            cases.append(dict(**row, base=frame["measured_base"], pixel=pixel, cue=cue.tolist(),
                                         true_center_in_base=center.tolist(), observed_front=qualified(options, cue) is not None,
                                         front_candidates=options))
                            row["prompt"] = pixel
                    else:
                        row["reason"] = "No coherent visible RGB-D prompt"
                    log.write(json.dumps(row, allow_nan=False)+"\n")
                    if "prompt" in row:
                        break
                else:
                    skipped.append(dict(**group, reason="No admissible acquired prompt" if job["proposals"]
                                        else "No collision-screened geometric candidate"))
                print(json.dumps(dict(tree=tree, accepted=len(cases), skipped=len(skipped))), flush=True)
    finally:
        probe.destroy_node()
        rclpy.try_shutdown()
    inputs = cfg["inputs"] | fingerprints([roster, root/"front_index.jsonl", root/"world.sdf", Path(wrist_view_data.__file__)])
    save(views/"protocol.json", dict(schema=wrist_view_data.SCHEMA, inputs=inputs, catalogue=cfg["catalogue"],
         detector=cfg["detector"], detector_fit_sha256=cfg["detector_fit_sha256"], actions=HYPOTHESES,
         cases=cases, skipped=skipped, scope="Native mounted RGB-D, finite retry budget and camera-only wrist actions."))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    f = sub.add_parser("freeze")
    for name in ("catalogue", "detector", "prior-roster", "prior-active", "map-protocol", "terrain", "output"):
        f.add_argument("--"+name, type=lambda s:Path(s).resolve(), required=True)
    c = sub.add_parser("capture-front")
    c.add_argument("--output", type=lambda s:Path(s).resolve(), required=True)
    a = p.parse_args()
    if a.action=="freeze":
        freeze(a)
    else:
        capture_front(a.output)


if __name__=="__main__":
    main()
