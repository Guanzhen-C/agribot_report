"""Capture programmed close-only interventions on one parked Gazebo fruit."""

import argparse
from collections import deque
from contextlib import ExitStack
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET

from moveit_msgs.msg import AllowedCollisionEntry, PlanningScene, PlanningSceneComponents
from moveit_msgs.srv import GetPlanningScene, GetStateValidity
import numpy as np
import rclpy
from scipy.spatial.transform import Rotation
import yaml

from agribot_hil_apple.harvest import FINGERS, Harvester, JOINTS, pose
from full_local import TaskHarvester, nsec, prepare, record_video, start_stack
from task_vla_rollout import WholePick, xyz
from task_vla_wire import Action
from .catalog import file_hash
from .chain_oracle import PADS
from .chain_sweep import PREGRASP_DISTANCE
from .contact_protocol import CAMERA_SEC, CLOSE_M, END_SEC, OFFSETS_MM, OPEN_M, RAMP_SEC, before_or_at, contact_label, relative
from .joint_stations import read, save


VALIDATION_GROUP = "probe_arm_with_fingers"


def add_validation_group(file):
    config = yaml.safe_load(file.read_text())
    params = config["/**"]["ros__parameters"]
    srdf = ET.fromstring(params["robot_description_semantic"])
    group = ET.SubElement(srdf, "group", name=VALIDATION_GROUP)
    ET.SubElement(group, "group", name="arm")
    for name in FINGERS:
        ET.SubElement(group, "joint", name=name)
    params["robot_description_semantic"] = ET.tostring(srdf, encoding="unicode")
    private = file.with_suffix(".probe.tmp")
    with private.open("x") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    # `prepare` links the runtime's original MoveIt file. Replace the link, not its target.
    private.replace(file)


def separate_probe_stem(arm, target):
    body, stem = deepcopy(target), deepcopy(target)
    stem.id = target.id+"__probe_stem"
    for part, index in ((body, 0), (stem, 1)):
        part.primitives = [target.primitives[index]]
        part.primitive_poses = [target.primitive_poses[index]]
    request = GetPlanningScene.Request(components=PlanningSceneComponents(
        components=PlanningSceneComponents.ALLOWED_COLLISION_MATRIX))
    acm = arm.call("/get_planning_scene", GetPlanningScene, request).scene.allowed_collision_matrix
    names = list(acm.entry_names)
    rows = [list(entry.enabled) for entry in acm.entry_values]
    for name in (body.id, stem.id, *PADS):
        if name not in names:
            names.append(name)
            for row in rows:
                row.append(False)
            rows.append([False]*len(names))
    for finger in PADS:
        for part, permitted in ((body, False), (stem, True)):
            i, j = names.index(part.id), names.index(finger)
            rows[i][j] = rows[j][i] = permitted
    acm.entry_names = names
    acm.entry_values = [AllowedCollisionEntry(enabled=row) for row in rows]
    scene = PlanningScene(allowed_collision_matrix=acm)
    scene.world.collision_objects = [body, stem]
    arm.apply_scene(scene)


class ContactHarvester(TaskHarvester):
    def __init__(self, scenario, output):
        self.trace = None
        self.recent_joints = deque(maxlen=16)
        super().__init__(scenario, output, None, 0., "left")

    def receive_joints(self, message):
        super().receive_joints(message)
        stamp = nsec(message.header.stamp)
        if all(name in message.name for name in JOINTS+FINGERS) and (
                not self.recent_joints or self.recent_joints[-1][0] < stamp):
            row = (stamp, [float(self.joints[n]) for n in JOINTS+FINGERS])
            self.recent_joints.append(row)
            if self.trace is not None:
                self.trace["joints"].append(row)

    def contact(self, index, message):
        if self.trace is not None:
            pairs = [(item.collision1_name, item.collision2_name) for item in message.states]
            self.trace["contacts"][index-1].append((nsec(message.header.stamp), pairs))

    def settle(self, seconds, origin):
        deadline = time.monotonic()+5.
        while relative(self.get_clock().now().nanoseconds, origin) < seconds:
            if time.monotonic() > deadline:
                raise TimeoutError("Simulation clock stalled during closure capture")
            rclpy.spin_once(self, timeout_sec=.016)

    def validate_close(self, ramp):
        for row in ramp[::5]:
            valid = self.call("/check_state_validity", GetStateValidity,
                              GetStateValidity.Request(robot_state=self.state(row), group_name=VALIDATION_GROUP))
            if not valid.valid:
                pairs = [(c.contact_body_1, c.contact_body_2) for c in valid.contacts]
                raise ValueError(f"Checked close state has a disallowed collision: {pairs}")

    def camera(self):
        rgb, meters, depth_stamp = self.fresh_wrist()
        return nsec(self.rgb.header.stamp), depth_stamp, rgb.copy(), meters.copy()

    def measure_closure(self, model, directory):
        start = np.array([self.joints[name] for name in JOINTS+FINGERS])
        if max(abs(start[-2:]-OPEN_M)) > .0004:
            raise RuntimeError("The measured jaws did not reset to the common open position")
        target = [*start[:-2], CLOSE_M, CLOSE_M]
        ramp = np.linspace(start, target, 41)
        delays = np.r_[np.full(40, RAMP_SEC/40), 0.]
        self.validate_close(ramp)
        trace = dict(joints=list(self.recent_joints), contacts=[[], []])
        self.trace = trace
        try:
            images = [self.camera()]
            origin = self.get_clock().now().nanoseconds
            self.send_samples(JOINTS+FINGERS, ramp, delays)
            for t in CAMERA_SEC:
                self.settle(t, origin)
                images.append(self.camera())
            self.settle(END_SEC, origin)
        finally:
            self.trace = None
        camera_stamps = [[a, b] for a, b, _, _ in images]
        try:
            pose_stamps = [before_or_at(trace["joints"], b) for _, b, _, _ in images]
            if (not all(a[1] < b[1] for a, b in zip(camera_stamps, camera_stamps[1:])) or
                    max(abs(relative(a, b)) for a, b in camera_stamps) > .065):
                raise ValueError("Closure cameras did not provide synchronized advancing feedback")
            camera_status = None
        except ValueError as exc:
            pose_stamps = []
            camera_status = str(exc)
        result = contact_label(trace["contacts"], origin, model)
        frames, streams = directory / "wrist.npz", directory / "contact_and_joints.json"
        np.savez_compressed(frames, rgb=np.stack([rgb for _, _, rgb, _ in images]),
                            depth_m=np.stack([m for _, _, _, m in images]), camera_ns=camera_stamps,
                            joint_at_frame_ns=[x[0] for x in pose_stamps], joint_names=JOINTS+FINGERS,
                            joints_at_frame=[x[1] for x in pose_stamps])
        save(streams, trace | dict(command_ns=origin, model=model, camera_ns=camera_stamps))
        return result | dict(command_ns=origin, wrist_file=str(frames), sensor_file=str(streams), camera_error=camera_status,
                             source_sha256={str(p): file_hash(p) for p in (frames, streams)})


def move(arm, dest, orientation):
    track = arm.cartesian(arm.state(), pose(dest, orientation))
    if len(track.points) >= 2:
        arm.execute(track)


def socket(observation, model):
    return next(item["socket_in_world"] for item in observation["fruits"] if item["model"] == model)


def collect(arm, manifest, output, park):
    base = arm.wait_observation()["base_in_world"]
    roll, pitch, yaw = Rotation.from_quat(base[3:]).as_euler("xyz")
    if (math.dist(base[:2], park[:2]) > .06 or abs(math.remainder(yaw-park[2], math.tau)) > .10 or
            abs(base[2]-manifest["spawn"][2]) > .25 or max(abs(roll), abs(pitch)) > .15):
        raise RuntimeError("Gazebo did not settle at the registered probe station")
    models = arm.candidates()
    if len(models) != 1 or len(models[0]) != 1:
        raise RuntimeError("The parked probe must bind exactly one annotated orchard fruit")
    pick = WholePick(arm, models[0], "left", output / "no_task_output")
    trials = []
    arm.parking_fixture(True)
    try:
        arm.transit_hold(False)
        arm.fingers(OPEN_M)
        pick.execute(Action.PREGRASP)
        target, _, _, _ = pick.paper_chain.read_target(pick.model)
        separate_probe_stem(arm, target)
        jaw = Rotation.from_quat(pick.q).apply([0., 1., 0.])
        zero = socket(arm.wait_observation(), pick.model)
        for i, offset in enumerate(OFFSETS_MM):
            folder = output / f"probe_{i:02d}"
            folder.mkdir()
            point = pick.target+(1e-3*offset[0])*jaw
            target = point+(PREGRASP_DISTANCE+1e-3*offset[1])*pick.direction
            row = dict(index=i, offset_mm=offset, intended_tcp_in_base=target.tolist())
            try:
                move(arm, point, pick.q)
                move(arm, target, pick.q)
            except (RuntimeError, ValueError) as exc:
                row.update(label="planning_rejected", reason=str(exc))
            else:
                measured = xyz(arm.fk().position)
                row.update(actual_tcp_in_base=measured.tolist(), tcp_error_m=float(np.linalg.norm(measured-target)))
                try:
                    arm.fingers(OPEN_M)
                    row.update(arm.measure_closure(pick.model, folder))
                except ValueError as exc:
                    row.update(label="planning_rejected", reason=str(exc))
                finally:
                    arm.fingers(OPEN_M)
            move(arm, pick.target, pick.q)
            drift = math.dist(socket(arm.wait_observation(), pick.model), zero)
            row.update(socket_drift_m=drift, site=manifest["paper_target_site"])
            save(folder / "outcome.json", row)
            trials.append(row)
            arm.event("contact_probe_recorded", probe=i, offset_mm=offset, label=row["label"], socket_drift_m=drift,
                      tcp_error_m=row.get("tcp_error_m"))
            if drift > .003:
                raise RuntimeError("Fruit moved after release; do not reuse the changed probe scene")
        Harvester.stow(arm)
        arm.transit_hold(True)
        return dict(base_in_world=base, model=pick.model, trials=trials, physical_can=False)
    finally:
        arm.parking_fixture(False)


def run(args):
    if (os.environ.get("ROS_LOCALHOST_ONLY") != "1" or os.environ.get("ROS_DOMAIN_ID") != "96" or
            not all(map(math.isfinite, args.park))):
        raise RuntimeError("Contact intervention worker requires a local loopback-only research scene")
    cat, output = read(args.catalogue), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    scene = output / "scene"
    chain = dict(weights=str(args.chain.resolve()), order="learned", budget=14, ik_sec=.32, plan_sec=.75,
                 overview_first=True, ik_priority=True)
    prepare(Path(cat["source"]), scene, True, args.park, True,
            wood_cache=Path(cat["wood_cache"]), video=args.video, paper_sites=[args.site], paper_chain=chain)
    add_validation_group(scene / "rdk/arm_moveit.yaml")
    os.environ["AGRIBOT_HIL_SCENE_ROOT"] = str(scene)
    rclpy.init()
    try:
        with ExitStack() as stack:
            start_stack(stack, scene, output, True)
            if args.video:
                stack.enter_context(record_video(output))
            arm = ContactHarvester(scene / "rdk", output)
            try:
                harvest = read(scene / "rdk/mission.json")
                result = collect(arm, harvest, output, args.park)
                save(output / "probe_summary.json", result | dict(site=args.site, park=args.park))
            except BaseException as exc:
                arm.event("contact_probe_failed", error=str(exc))
                raise
            finally:
                arm.destroy_node()
    finally:
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalogue", "chain", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--site", required=True)
    parser.add_argument("--park", nargs=3, type=float, required=True)
    parser.add_argument("--video", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
