"""Measure and audit dual-target optical eligibility at registered parked views."""

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path

import numpy as np
import rclpy
from scipy.spatial.transform import Rotation

from simulate import gazebo
from .body_capture import observe, render_scene
from .catalog import file_hash
from .fruit_target import LITE6_SHOULDER, RADIAL_APPLE_M, TargetDetector, bind, ordered_pair
from .joint_stations import read, save
from .pair_stations import SCHEMA
from .survey import Probe


def assess(frame, detector, items, **envelope):
    choices, probabilities = detector.predict(frame["rgb"], frame["depth_m"], frame["camera_in_base"],
                                              frame["fov"], LITE6_SHOULDER, **envelope)
    outcome = dict(choices=choices, ordered_candidates=None, identity_match=False)
    try:
        selected = ordered_pair(choices)
        outcome["ordered_candidates"] = selected
    except ValueError as error:
        return outcome | dict(error=str(error)), probabilities
    # This is an assessment of a fixed observation. Identity is never used to order detections.
    xyz, q = frame["measured_base"][:3], frame["measured_base"][3:]
    world_to_base = Rotation.from_quat(q).inv()
    centers = {j["site"]: world_to_base.apply(np.array(j["socket_pose"][:3])+Rotation.from_euler(
        "xyz", j["socket_pose"][3:]).apply([0., 0., -RADIAL_APPLE_M])-xyz) for j in items}
    try:
        associations = [bind(c, centers) for c in selected]
    except ValueError as error:
        return outcome | dict(error=str(error)), probabilities
    bound = [row[0] for row in associations]
    expected = [item["site"] for item in items]
    outcome.update(identity_match=bound == expected, bound_sites=bound, registered_sites=expected,
                   bound_errors_m=[row[1] for row in associations])
    return outcome, probabilities


def survey(args):
    protocol = read(args.protocol)
    catalog_file = Path(protocol["catalog"])
    catalog = read(catalog_file)
    if protocol["schema"] != SCHEMA or file_hash(catalog_file) != protocol["catalog_sha256"]:
        raise ValueError("Use the frozen two-target protocol")
    for path, sha in catalog["fingerprints"].items():
        if file_hash(Path(path)) != sha:
            raise ValueError(f"Changed orchard input: {path}")
    detector = TargetDetector(Path(protocol["detector"]), "rgbd_counterfactual", protocol["detector_fit_sha256"])
    inventory = {item["site"]: item for item in catalog["sites"]}
    plan = [(j, index, p) for j in protocol["jobs"] for index, p in enumerate(j["proposals"])]
    root = args.output.resolve()
    with (Path("/tmp") / f"orchard-rgbd-{os.getuid()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root.mkdir(parents=True, exist_ok=False)
        registration = dict(protocol=str(args.protocol.resolve()), protocol_sha256=file_hash(args.protocol),
                            detector=detector.provenance, count=len(plan))
        save(root / "configuration.json", registration)
        (root / "frames").mkdir()
        render_scene(Path(catalog["source"]), root / "world.sdf", True)
        records = []
        rclpy.init()
        probe = Probe()
        try:
            with gazebo(root, root / "gazebo.log") as (process, _):
                probe.wait_for_simulator()
                for job, index, p in plan:
                    if process.poll() is not None:
                        raise RuntimeError("Dual target camera simulation stopped")
                    key = f"{job['tree']}_{index}"
                    items = [inventory[site] for site in p["sites"]]
                    row = dict(tree=job["tree"], stratum=job["stratum"], index=index, route_clear=p["route_clear"],
                               registered_sites=p["sites"], id=key)
                    try:
                        frame, _ = observe(probe, p, items[0])
                    except (RuntimeError, TimeoutError) as error:
                        row.update(identity_match=False, error=str(error))
                    else:
                        outcome, probability = assess(frame, detector, items)
                        file = root / "frames" / (key+".npz")
                        np.savez_compressed(file, **frame, probability=probability)
                        row.update(outcome, file=str(file.relative_to(root)), sha256=file_hash(file))
                    records.append(row)
                    save(root / "frames" / (key+".json"), row)
        finally:
            probe.destroy_node()
            rclpy.try_shutdown()
        summary = dict(records=records, planned_stops=len(plan), measured_stops=sum("file" in r for r in records),
                       observed_ready=sum(r["identity_match"] for r in records),
                       ready_by_stratum=dict(Counter(r["stratum"] for r in records if r["identity_match"])),
                       ready_forward=sum(r["identity_match"] and r["route_clear"] for r in records),
                       scope="Optical eligibility at a fixed simulated pose; no arm or drive success")
        save(root / "summary.json", summary | registration)
        print(json.dumps({k: v for k, v in summary.items() if k != "records"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("protocol", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("95", "1"):
        parser.error("Use run_survey.sh pair in its private loopback-only domain")
    survey(parser.parse_args())


if __name__ == "__main__":
    main()
