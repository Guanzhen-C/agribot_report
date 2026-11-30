"""Render registered no-fruit interventions from unseen parked chassis viewpoints."""

import argparse
from collections import Counter
import fcntl
import json
import math
import os
from pathlib import Path

import numpy as np
import rclpy
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from orchard_data import PAPER_OVERVIEW_POSE
from simulate import gazebo
from task_vla_wire import OVERVIEW_FOV
from .body_capture import observe, render_scene
from .catalog import file_hash
from .collect import read, save
from .survey import Probe
from .survey_counterfactual import pixel_instances, remove_fruit


SCHEMA = "mounted-paired-unseen-stop-v1"


def pose_jobs(protocol, live):
    exclude_trees = {job["tree"] for job in live["selected"]}
    cases, views = [], []
    for job in protocol["jobs"]:
        poses = sorted((p for p in job["poses"] if p["projected_uv"] is not None),
                       key=lambda p: (not p["route_clear"], p["priority"]))
        case = dict(site=job["site"], tree=job["tree"], views=[])
        cases.append(case)
        if job["tree"] in exclude_trees:
            case["reason"] = "already_driven"
            continue
        if not poses:
            case["reason"] = "no_visible_geometric_candidate"
            continue
        original = poses[0]
        choices = [original]
        for option in poses[1:]:
            dxy = math.dist(option["park"][:2], original["park"][:2])
            da = abs(math.remainder(option["park"][2]-original["park"][2], math.tau))
            if dxy <= .33 and da <= .43 and (dxy >= .08 or da >= .14):
                choices.append(option)
                break
        for index, p in enumerate(choices):
            identifier = f"{job['site']}_mounted{index}"
            case["views"].append(identifier)
            views.append(dict(id=identifier, site=job["site"], tree=job["tree"], base=p["base"], park=p["park"],
                              pair_index=index, route_clear=p["route_clear"]))
    return cases, views


def collect(args):
    catalogue, protocol, live = read(args.catalog), read(args.protocol), read(args.live)
    if file_hash(args.catalog) != protocol["catalog_sha256"] or file_hash(args.protocol) != live["protocol_sha256"]:
        raise ValueError("Use the registered parking protocol and corresponding live roster")
    for file, sha in catalogue["fingerprints"].items():
        if file_hash(Path(file)) != sha:
            raise ValueError(f"Pinned orchard input changed: {file}")
    cases, jobs = pose_jobs(protocol, live)
    source = Path(catalogue["source"])
    inventory = catalogue["sites"]
    index = cKDTree(np.stack([np.asarray(s["socket_pose"][:3])+Rotation.from_euler("xyz", s["socket_pose"][3:]).apply([0., 0., -.032])
                             for s in inventory]))
    ordinal = {s["site"]: i+1 for i, s in enumerate(inventory)}
    root = args.output.resolve()
    with (Path("/tmp") / f"orchard-rgbd-{os.getuid()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root.mkdir(parents=True, exist_ok=False)
        save(root / "protocol.json", dict(schema=SCHEMA, catalog=str(args.catalog.resolve()),
             catalog_sha256=file_hash(args.catalog), park_protocol_sha256=file_hash(args.protocol),
             live_roster_sha256=file_hash(args.live), excluded_live_trees=sorted(j["tree"] for j in live["selected"]),
             mounts=list(PAPER_OVERVIEW_POSE), fov=OVERVIEW_FOV, cases=cases, jobs=jobs,
             scope="Fixed visual chassis and matched renders; does not transfer actual vehicle control or contact"))
        outcomes = {job["id"]: {} for job in jobs}
        for step in ("native", "empty"):
            folder = root / step
            folder.mkdir()
            world = folder / "world.sdf"
            render_scene(source, world, True)
            if step == "empty":
                save(root / "removed_models.json", dict(models=remove_fruit(world), sha256=file_hash(world)))
            rclpy.init()
            probe = Probe()
            try:
                with gazebo(folder, folder / "gazebo.log") as (process, _):
                    probe.wait_for_simulator()
                    for job in jobs:
                        if process.poll() is not None:
                            raise RuntimeError("Mounted RGB-D renderer stopped")
                        try:
                            datum, _ = observe(probe, job, inventory[ordinal[job["site"]]-1])
                        except (TimeoutError, RuntimeError) as error:
                            outcomes[job["id"]][step] = dict(error=str(error))
                        else:
                            file = folder / (job["id"]+".npz")
                            np.savez_compressed(file, **datum)
                            outcomes[job["id"]][step] = dict(file=str(file.relative_to(root)), sha256=file_hash(file))
            finally:
                probe.destroy_node()
                rclpy.try_shutdown()
            save(root / f"{step}_captures.json", outcomes)
        masks = root / "masks"
        masks.mkdir()
        for job in jobs:
            row = outcomes[job["id"]]
            if not all("file" in row[view] for view in ("native", "empty")):
                continue
            with np.load(root / row["native"]["file"], allow_pickle=False) as native, np.load(root / row["empty"]["file"], allow_pickle=False) as empty:
                camera, other = native["camera_in_world"], empty["camera_in_world"]
                if math.dist(camera[:3], other[:3]) > 1e-5 or abs(np.dot(camera[3:], other[3:])) < 1.-1e-5:
                    raise ValueError("Matched samples are not registered to the same viewpoint")
                labels, _ = pixel_instances(native["depth_m"], empty["depth_m"], camera, index, OVERVIEW_FOV)
            path = masks / (job["id"]+".npz")
            target = ordinal[job["site"]]
            np.savez_compressed(path, instances=labels, target_ordinal=target)
            row.update(mask=str(path.relative_to(root)), mask_sha256=file_hash(path), target_pixels=int((labels == target).sum()),
                       labelled_trees=sorted({inventory[int(i)-1]["tree"] for i in np.unique(labels) if i > 0}))
        eligible = [r for r in outcomes.values() if "mask" in r]
        summary = dict(cases=dict(Counter(c.get("reason", "mounted_capture") for c in cases)), shots=len(jobs),
                       complete=len(eligible), views_with_own_target=sum(r["target_pixels"] > 0 for r in eligible), records=outcomes)
        save(root / "summary.json", summary)
        print(json.dumps({k: v for k, v in summary.items() if k != "records"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "protocol", "live", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("95", "1"):
        parser.error("Use run_survey.sh mounted in its private loopback-only domain")
    collect(parser.parse_args())


if __name__ == "__main__":
    main()
