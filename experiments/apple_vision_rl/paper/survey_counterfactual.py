"""Label observed fruit-associated pixels by re-rendering the same orchard without fruit."""

import argparse
from collections import Counter
import fcntl
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from simulate import gazebo
from .catalog import file_hash
from .collect import read, save
from .survey import FOV, HEIGHT, WIDTH, Probe, survey_scene


MIN_DEPTH_CHANGE = .006
MAX_BODY_DISTANCE = .056
METHOD = "counterfactual-native-fruit-render-mask-v1"


def empty_orchard(source, path):
    survey_scene(source, path)
    return remove_fruit(path)


def remove_fruit(path):
    tree = ET.parse(path)
    world = tree.find("world")
    removed = []
    for model in world.findall("model"):
        name = model.get("name", "")
        if name == "orchard_background_apples" or name.startswith("harvest_apple_"):
            removed.append(name)
            world.remove(model)
    if "orchard_background_apples" not in removed or len(removed) <= 1:
        raise ValueError("Unexpected orchard inventory in the camera-only source scene")
    tree.write(path, encoding="utf-8")
    return removed


def pixel_instances(grown_depth, removed_depth, camera, index, fov=FOV):
    if grown_depth.shape != (HEIGHT, WIDTH) or removed_depth.shape != grown_depth.shape:
        raise ValueError("RGB-D camera pair dimensions differ from the registered probe")
    grown = np.isfinite(grown_depth) & (grown_depth > .02)
    empty = np.isfinite(removed_depth) & (removed_depth > .02)
    front = grown & ~empty
    both = grown & empty
    front[both] = removed_depth[both]-grown_depth[both] >= MIN_DEPTH_CHANGE
    rows, cols = np.nonzero(front)
    depth = grown_depth[rows, cols]
    focal = WIDTH/(2*math.tan(fov/2.))
    optical = np.stack((depth, (WIDTH/2-cols)/focal*depth, (HEIGHT/2-rows)/focal*depth), axis=1)
    mask = np.zeros(grown_depth.shape, dtype=np.uint16)
    if len(depth):
        points = Rotation.from_quat(camera[3:]).apply(optical)+camera[:3]
        distance, ordinal = index.query(points, distance_upper_bound=MAX_BODY_DISTANCE)
        valid = np.isfinite(distance)
        mask[rows[valid], cols[valid]] = ordinal[valid]+1
    return mask, int(front.sum())


def observe(probe, path, item, index, inventory):
    with np.load(path, allow_pickle=False) as measured:
        camera = measured["camera_in_world"]
        if measured["site"].item() != item["site"] or measured["tree"].item() != item["tree"]:
            raise ValueError("Frozen source image no longer matches the inventory")
        blank = probe.take(camera[:3], camera[3:])
        reached = blank["camera_in_world"]
        if np.linalg.norm(camera[:3]-reached[:3]) > 1e-5 or abs(np.dot(camera[3:], reached[3:])) < 1.-1e-5:
            raise ValueError("Camera pose does not match the original observation")
        instances, before_filter = pixel_instances(measured["depth_m"], blank["depth_m"], camera, index)
        unique, counts = np.unique(instances[instances > 0], return_counts=True)
        visible = [dict(site=inventory[int(k)-1]["site"], tree=inventory[int(k)-1]["tree"], pixels=int(n))
                   for k, n in zip(unique, counts, strict=True)]
        data = dict(instances=instances, negative_rgb=blank["rgb"], negative_depth_m=blank["depth_m"],
                    camera_in_world=camera, negative_camera_in_world=reached, negative_rgb_stamp_ns=blank["rgb_stamp_ns"],
                    negative_depth_stamp_ns=blank["depth_stamp_ns"])
    return data, dict(site=item["site"], tree=item["tree"], source_sha256=file_hash(path),
                      depth_difference_pixels=before_filter, labelled_pixels=int(np.count_nonzero(instances)), visible=visible)


def run(args):
    catalogue = read(args.catalog)
    source = args.survey.resolve()
    survey = read(source / "survey.json")
    digest = file_hash(args.catalog)
    if survey["catalog_sha256"] != digest or not all(survey["sites"].get(s["site"], {}).get("captured") for s in catalogue["sites"]):
        raise ValueError("Counterfactual rendering requires an intact complete orchard survey")
    for file, sha in catalogue["fingerprints"].items():
        if file_hash(Path(file)) != sha:
            raise ValueError(f"Orchard input changed: {file}")
    inventory = catalogue["sites"]
    if len(inventory) >= np.iinfo(np.uint16).max:
        raise ValueError("Too many native fruit for the instance index")
    centres = np.stack([np.asarray(s["socket_pose"][:3])+Rotation.from_euler("xyz", s["socket_pose"][3:]).apply([0, 0, -.032])
                        for s in inventory])
    index = cKDTree(centres)
    config = dict(method=METHOD, catalog=str(args.catalog.resolve()), catalog_sha256=digest,
                  survey=str(source), survey_sha256=file_hash(source / "survey.json"), depth_threshold_m=MIN_DEPTH_CHANGE,
                  association_radius_m=MAX_BODY_DISTANCE, indices=[s["site"] for s in inventory],
                  scope="Actual paired Gazebo rendering, not human annotation or field segmentation ground truth")
    root = args.output.resolve()
    with (Path("/tmp") / f"orchard-rgbd-{os.getuid()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root.mkdir(parents=True, exist_ok=True)
        protocol = root / "protocol.json"
        if protocol.is_file() and read(protocol) != config:
            raise ValueError("Counterfactual corpus was registered to different input data")
        if not protocol.is_file():
            save(protocol, config)
        directory = root / "pairs"
        directory.mkdir(exist_ok=True)
        plan = [s for s in inventory if not (directory / f"{s['site']}.json").is_file()][:args.limit]
        if plan:
            removed = empty_orchard(Path(catalogue["source"]), root / "world.sdf")
            save(root / "rendered_scene.json", dict(removed_models=removed, world_sha256=file_hash(root / "world.sdf")))
            rclpy.init()
            probe = Probe()
            try:
                with gazebo(root, root / "gazebo.log") as (process, _):
                    probe.wait_for_simulator()
                    for i, item in enumerate(plan):
                        if process.poll() is not None:
                            raise RuntimeError("Counterfactual camera simulation stopped early")
                        site = item["site"]
                        path = source / survey["sites"][site]["file"]
                        try:
                            data, metadata = observe(probe, path, item, index, inventory)
                        except TimeoutError as error:
                            metadata = dict(site=site, tree=item["tree"], error=str(error))
                        else:
                            archive = directory / f"{site}.npz"
                            np.savez_compressed(archive, **data)
                            metadata.update(archive=archive.name, archive_sha256=file_hash(archive))
                        save(directory / f"{site}.json", metadata)
                        if (i+1) % 64 == 0:
                            print(json.dumps(dict(accounted_in_current_run=i+1, scheduled=len(plan))), flush=True)
            finally:
                probe.destroy_node()
                rclpy.try_shutdown()
        rows = [read(file) for file in sorted(directory.glob("*.json"))]
        counts = Counter("timeout" if "error" in row else "visible" if row["labelled_pixels"] else "no_mask" for row in rows)
        summary = dict(registered=len(inventory), accounted=len(rows), counts=dict(counts),
                       native_body_pixels=sum(row.get("labelled_pixels", 0) for row in rows),
                       visible_instances=len({item["site"] for row in rows for item in row.get("visible", [])}))
        save(root / "summary.json", summary)
        print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("catalog", "survey", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("95", "1"):
        parser.error("Use run_survey.sh mask in its private loopback-only domain")
    if args.limit is not None and args.limit < 1:
        parser.error("Limit must be positive")
    run(args)


if __name__ == "__main__":
    main()
