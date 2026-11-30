"""Collect a physically realized, no-detachment RGB-D approach contrast in Gazebo."""

import argparse
from contextlib import ExitStack
import math
import os
from pathlib import Path

import numpy as np
import rclpy
from scipy.spatial.transform import Rotation

from agribot_hil_apple.harvest import FINGERS, JOINTS, Harvester
from full_local import nsec, prepare, start_stack
from task_vla_rollout import WholePick, quaternion, xyz
from task_vla_wire import Action
from .approach_plan import MAX_ERROR_M, MAX_SOCKET_DRIFT_M, NATIVE_MM, SCHEMA
from .catalog import file_hash
from .chain_sweep import PREGRASP_DISTANCE
from .contact_protocol import OPEN_M, before_or_at
from .contact_trial import ContactHarvester, add_validation_group, move, separate_probe_stem, socket
from .joint_stations import read, save


def snapshot(pick, path, dest, after):
    arm = pick.arm
    body = arm.wait_observation()
    fresh = lambda stamp: (stamp > after[0] and pick.overview_matches(stamp, after=after[1]))
    rgb, depth, stamp = arm.fresh_wrist(fresh)
    overview, overview_ns = pick.overview_frame(pick.matched_overview)
    rgb_ns = nsec(arm.rgb.header.stamp)
    joint_ns, joints = before_or_at(arm.recent_joints, stamp)
    if max(abs(value-OPEN_M) for value in joints[-2:]) > .0004:
        raise ValueError("Observation does not contain a measured open jaw")
    tcp = arm.fk(arm.state(joints))
    center = xyz(tcp.position)
    position_error = float(np.linalg.norm(center-dest))
    tcp_pose = [*center, *quaternion(tcp.orientation)]
    base = body["base_in_world"]
    np.savez_compressed(path, wrist_rgb=rgb, wrist_depth_m=depth, overview_rgb=overview,
                        wrist_rgb_ns=rgb_ns, depth_ns=stamp, overview_ns=overview_ns,
                        joint_ns=joint_ns, joint_names=JOINTS+FINGERS, joints=joints,
                        tcp_in_base=tcp_pose, base_in_world=base,
                        measured_base_speed=body["base_speed"], measured_base_yaw_rate=body["base_yaw_rate"])
    return dict(path=str(path), sha256=file_hash(path), position_in_base=tcp_pose[:3],
                tcp_error_m=position_error, matched_ns=[stamp, overview_ns])


def collect(arm, mission, job, output):
    park = job["park"]
    base = arm.wait_observation()["base_in_world"]
    roll, pitch, yaw = Rotation.from_quat(base[3:]).as_euler("xyz")
    if (not np.isfinite(base).all() or math.dist(base[:2], park[:2]) > .06 or
            abs(math.remainder(yaw-park[2], math.tau)) > .10 or
            abs(base[2]-mission["spawn"][2]) > .25 or max(abs(roll), abs(pitch)) > .15):
        raise RuntimeError("Research vehicle did not settle at the declared park")
    models = arm.candidates()
    if len(models) != 1 or len(models[0]) != 1:
        raise RuntimeError("Expected one registered fruit for measurement, not visual selection")
    pick = WholePick(arm, models[0], "left", output/"unused_task_dir")
    rows = []
    arm.parking_fixture(True)
    try:
        arm.transit_hold(False)
        arm.fingers(OPEN_M)
        pick.execute(Action.PREGRASP)
        fruit, _, _, _ = pick.paper_chain.read_target(pick.model)
        separate_probe_stem(arm, fruit)
        lateral = Rotation.from_quat(pick.q).apply([0., 1., 0.])
        socket_start = socket(arm.wait_observation(), pick.model)
        anchor = snapshot(pick, output/"staging_open.npz", pick.target, (-1, -1))
        if anchor["tcp_error_m"] > MAX_ERROR_M:
            raise RuntimeError("Measured staging pose did not match checked planner pose")
        save(output/"staging.json", dict(**anchor, base=base, model=pick.model, socket_start=socket_start,
             scope="Only the measured open snapshot is a model input; planned target and contact are labels/audit data."))
        last = anchor["matched_ns"]
        for probe in job["probes"]:
            directory = output/f"probe_{probe['index']:02d}"
            directory.mkdir()
            origin = pick.target+.001*probe["jaw_mm"]*lateral
            dest = origin+.001*probe["along_mm"]*pick.direction
            row = dict(probe, model=pick.model, site=job["site"], intended_tcp_in_base=dest.tolist(), observation=None)
            try:
                move(arm, origin, pick.q)
                move(arm, dest, pick.q)
            except (RuntimeError, ValueError) as exc:
                row.update(label="station_motion_rejected", reason=str(exc))
            else:
                arm.fingers(OPEN_M)
                try:
                    row["observation"] = snapshot(pick, directory/"preclose.npz", dest, last)
                    last = row["observation"]["matched_ns"]
                    if row["observation"]["tcp_error_m"] > MAX_ERROR_M:
                        raise ValueError("Measured TCP unsuitable for the registered intervention")
                except (TimeoutError, ValueError) as exc:
                    row.update(label="missing_observation", reason=str(exc))
                else:
                    try:
                        row.update(arm.measure_closure(pick.model, directory))
                    except ValueError as exc:
                        row.update(label="closure_motion_rejected", reason=str(exc))
                    finally:
                        arm.fingers(OPEN_M)
            try:
                move(arm, origin, pick.q)
                move(arm, pick.target, pick.q)
                observation = arm.wait_observation()
                row.update(socket_drift_m=math.dist(socket(observation, pick.model), socket_start),
                           base_drift_m=math.dist(observation["base_in_world"][:3], base[:3]))
            except (RuntimeError, ValueError) as exc:
                row.update(return_error=str(exc))
            save(directory/"outcome.json", row)
            rows.append(row)
            arm.event("approach_probe_recorded", probe_name=probe["name"], position_mm=probe["along_mm"], label=row["label"],
                      socket_drift_m=row.get("socket_drift_m"), return_error=row.get("return_error"))
            if (row.get("socket_drift_m", math.inf) > MAX_SOCKET_DRIFT_M or
                    row.get("base_drift_m", math.inf) > .008 or row["label"] == "other_contact"):
                raise RuntimeError("Cannot continue with a moved tree fixture, shifted base or other contact")
        Harvester.stow(arm)
        arm.transit_hold(True)
        return dict(job=job, model=pick.model, base_in_world=base, trials=rows, physical_can=False)
    finally:
        arm.destroy_subscription(pick.overview_sub)
        if pick.overview_depth_sub is not None:
            arm.destroy_subscription(pick.overview_depth_sub)
        arm.parking_fixture(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--job", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = read(args.plan)
    if (plan["schema"] != SCHEMA or NATIVE_MM*.001 != PREGRASP_DISTANCE or
            os.environ.get("ROS_LOCALHOST_ONLY") != "1" or os.environ.get("ROS_DOMAIN_ID") != "96"):
        raise RuntimeError("Unexpected isolated research environment")
    job, = (x for x in plan["jobs"] if x["id"] == args.job)
    if not job["footprint_clear"]:
        raise ValueError("Uncertified stationary footprint")
    catalog = read(Path(plan["catalogue"]))
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    scene = output/"scene"
    chain = dict(weights=plan["chain"], order="learned", budget=14, ik_sec=.32, plan_sec=.75,
                 overview_first=True, ik_priority=True)
    prepare(Path(catalog["source"]), scene, True, job["park"], True, wood_cache=Path(catalog["wood_cache"]),
            paper_sites=[job["site"]], paper_chain=chain)
    add_validation_group(scene/"rdk/arm_moveit.yaml")
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    rclpy.init()
    try:
        with ExitStack() as stack:
            start_stack(stack, scene, output, True)
            arm = ContactHarvester(scene/"rdk", output)
            try:
                result = collect(arm, read(scene/"rdk/mission.json"), job, output)
                save(output/"probe_summary.json", result)
            except Exception as exc:
                arm.event("approach_capture_failed", error=str(exc))
                raise
            finally:
                arm.destroy_node()
    finally:
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
