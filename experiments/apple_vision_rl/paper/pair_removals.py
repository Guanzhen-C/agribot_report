"""Hide one fruit at a time without changing park, optics or the other fruit."""

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

from gazebo_msgs.msg import EntityState
from gazebo_msgs.srv import SetEntityState
from geometry_msgs.msg import Point, Pose, Quaternion
import numpy as np
import rclpy
from scipy.spatial.transform import Rotation

from simulate import gazebo
from .body_capture import observe, render_scene
from .catalog import file_hash
from .fruit_target import LITE6_SHOULDER, TargetDetector, ordered_pair
from .joint_stations import read, save
from .pair_stations import SCHEMA
from .pair_survey import assess
from .survey import Probe


def editable_fruit(source, path, names, inventory):
    render_scene(source, path, True)
    scene = ET.parse(path)
    world = scene.find("world")
    link = world.find("model[@name='orchard_background_apples']/link")
    mapping = {}
    for name in names:
        if name.startswith("harvest_apple_"):
            transform = inventory[name]["socket_pose"]
            mapping[name] = (name, transform[:3], Rotation.from_euler("xyz", transform[3:]).as_quat().tolist())
            continue
        model = ET.SubElement(world, "model", name="editable_"+name)
        ET.SubElement(model, "static").text = "true"
        part = ET.SubElement(model, "link", name="original_visuals")
        for suffix in ("apple", "stem"):
            visual = link.find(f"visual[@name='{name}_{suffix}']")
            if visual is None:
                raise ValueError(f"Missing visual for {name}")
            link.remove(visual)
            part.append(visual)
        mapping[name] = (model.attrib["name"], [0., 0., 0.], [0., 0., 0., 1.])
    scene.write(path, encoding="utf-8")
    return mapping


def move(probe, name, xyz, q):
    state = EntityState(name=name, reference_frame="world", pose=Pose(position=Point(x=xyz[0], y=xyz[1], z=xyz[2]),
                       orientation=Quaternion(x=q[0], y=q[1], z=q[2], w=q[3])))
    probe.call(probe.set_state, SetEntityState.Request(state=state))


def changed_at(center, before, after):
    u, v = center
    view = np.s_[v-6:v+7, u-6:u+7]
    first, last = before[view], after[view]
    a, b = np.isfinite(first), np.isfinite(last)
    both = a & b
    return int((a & ~b).sum()+np.count_nonzero((last[both]-first[both]) > .010))


def run(args):
    protocol, survey = read(args.protocol), read(args.survey)
    if protocol["schema"] != SCHEMA or survey["protocol_sha256"] != file_hash(args.protocol):
        raise ValueError("Use the original two-target observation ledger")
    file = Path(protocol["catalog"])
    if file_hash(file) != protocol["catalog_sha256"]:
        raise ValueError("The registered orchard catalogue changed")
    catalogue = read(file)
    for path, sha in catalogue["fingerprints"].items():
        if file_hash(Path(path)) != sha:
            raise ValueError(f"Changed orchard input: {path}")
    inventory = {item["site"]: item for item in catalogue["sites"]}
    detector = TargetDetector(Path(protocol["detector"]), "rgbd_counterfactual", protocol["detector_fit_sha256"])
    first = {}
    for row in survey["records"]:
        if row["identity_match"]:
            first.setdefault(row["tree"], row)
    trees = {j["tree"]: j for j in protocol["jobs"]}
    plan = [(row, trees[tree]["proposals"][row["index"]]) for tree, row in first.items()]
    if not plan:
        raise ValueError("No dual-target views were qualified")
    root = args.output.resolve()
    with (Path("/tmp") / f"orchard-rgbd-{os.getuid()}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        root.mkdir(parents=True, exist_ok=False)
        save(root / "protocol.json", dict(protocol_sha256=file_hash(args.protocol), survey_sha256=file_hash(args.survey),
             detector=detector.provenance, views=[r["id"] for r, _ in plan], stages=["native", "remove_left", "remove_right"]))
        mapping = editable_fruit(Path(catalogue["source"]), root / "world.sdf",
                                 sorted({site for row, _ in plan for site in row["registered_sites"]}), inventory)
        rows = []
        rclpy.init()
        probe = Probe()
        try:
            with gazebo(root, root / "gazebo.log") as (process, _):
                probe.wait_for_simulator()
                for source, job in plan:
                    if process.poll() is not None:
                        raise RuntimeError("Single-fruit visual intervention stopped")
                    pair = [inventory[site] for site in job["sites"]]
                    baseline, _ = observe(probe, job, pair[0])
                    native, probabilities = assess(baseline, detector, pair)
                    np.savez_compressed(root / (source["id"]+"_native.npz"), **baseline, probability=probabilities)
                    for index, name in enumerate(("left", "right")):
                        removed = job["sites"][index]
                        model, xyz, q = mapping[removed]
                        move(probe, model, [0., 0., -60.], q)
                        try:
                            frame, _ = observe(probe, job, pair[0])
                        finally:
                            move(probe, model, xyz, q)
                        choices, score = detector.predict(frame["rgb"], frame["depth_m"], frame["camera_in_base"],
                                                          frame["fov"], LITE6_SHOULDER)
                        valid = True
                        try:
                            candidates = ordered_pair(choices)
                        except ValueError:
                            valid, candidates = False, None
                        archive = root / f"{source['id']}_{name}_absent.npz"
                        np.savez_compressed(archive, **frame, probability=score)
                        pixels = changed_at(source["ordered_candidates"][index]["uv"], baseline["depth_m"], frame["depth_m"])
                        row = dict(id=source["id"], tree=source["tree"], side=name, removed=removed, baseline_ready=native["identity_match"],
                                   depth_change_pixels=pixels, optical_intervention_verified=pixels >= 8,
                                   blind_gate_passed=valid, blind_candidates=candidates,
                                   eligible_count=sum(r["coarse_reach"] for r in choices), file=archive.name, sha256=file_hash(archive))
                        save(root / f"{source['id']}_{name}.json", row)
                        rows.append(row)
        finally:
            probe.destroy_node()
            rclpy.try_shutdown()
        counts = Counter("unchanged_native_pair" if not r["baseline_ready"] else "no_depth_change" if not r["optical_intervention_verified"] else
                         "false_pair" if r["blind_gate_passed"] else "rejected" for r in rows)
        summary = dict(trees=len(plan), planned=2*len(plan), observed=len(rows), counts=dict(counts), records=rows,
                       scope="Only perception; no motion, object identity is not supplied to the blind gate")
        save(root / "summary.json", summary)
        print(json.dumps({k: v for k, v in summary.items() if k != "records"}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("protocol", "survey", "output"):
        parser.add_argument("--"+field, type=Path, required=True)
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("95", "1"):
        parser.error("Use run_survey.sh remove-pair on its private loopback domain")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
