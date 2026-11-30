"""Retry stowed demonstrations that never received a complete stationary startup packet."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

from ..parked_scene import FINGERS, JOINTS
from . import orchard_physical_pick as physical, orchard_stowed_adaptive as adaptive
from . import orchard_stowed_collection as batch
from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import FIXED_PARKING_LIBRARY, add_fixed_parking
from .joint_stations import read, save
from .orchard_mobile_reserved_parking import fixed


def startup_failure(folder, key):
    log = (folder / "results" / f"{key}.log").read_text()
    harvest = folder / "trials" / key / "harvest.json"
    if not harvest.is_file() or (folder / "trials" / key / "arm_commands.jsonl").is_file():
        return False
    events = read(harvest)["events"]
    return ("KeyError: 'manipulator_joint1'" in log or "settling timed out" in log) and not any(
        event["event"] in ("stowing_arm", "continuous_teacher_rate_check", "continuous_bilateral_dwell") for event in events)


def prepare(previous, fixture, out):
    source = previous / "protocol.json"
    config = read(source)
    if config["schema"] != batch.SCHEMA or fixture.name != FIXED_PARKING_LIBRARY:
        raise ValueError("Use the registered stationary batch and research-only parking fixture")
    pins = config["inputs"] | fingerprints([source, fixture, Path(__file__), Path(fixed.__code__.co_filename),
        Path(add_fixed_parking.__code__.co_filename)])
    require_hashes(pins)
    tasks = []
    for case in config["tasks"]:
        key = case["key"]
        status = previous / "results" / f"{key}.json"
        receipt = read(status)
        if receipt["case"] != case:
            raise ValueError("The retry must use the same original recorded stop")
        if receipt["verified"] or not startup_failure(previous, key):
            continue
        tasks.append(case)
        pins.update(fingerprints([status, status.with_suffix(".log"), previous / "trials" / key / "harvest.json"]))
    if not tasks:
        raise ValueError("No startup-only failures with preserved evidence")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "protocol.json", config | dict(tasks=tasks, inputs=pins, fixture=str(fixture),
        scope="Reuse the exact evidenced pose, wait for all joints before stow validation, and park with a native Gazebo constraint."))
    print(json.dumps(dict(original_startup_retries=len(tasks), original_fruit=len({c['site'] for c in tasks}))), flush=True)


def worker(root, key):
    environment = os.environ
    if ((environment.get("ROS_DOMAIN_ID"), environment.get("ROS_LOCALHOST_ONLY")) != ("96", "1")
            or environment.get("ROS_DISCOVERY_SERVER") or 'id="96"' not in environment.get("CYCLONEDDS_URI", "")):
        raise RuntimeError("The teacher is permitted only in the isolated software-only orchard")
    config = read(root / "protocol.json")
    require_hashes(config["inputs"])
    fixture = Path(config["fixture"])
    mount_physics, teacher_class = physical.mount_physics, physical.teacher_class

    def mount(scene, plugin, trace, stiffness):
        mount_physics(scene, plugin, trace, stiffness)
        add_fixed_parking(scene / "world.sdf", fixture)

    def teacher(*args):
        class ReadyTeacher(teacher_class(*args)):
            parking_fixture = fixed
            _initial_feedback_verified = False

            def wait_joint_goal(self, target, sim_duration):
                if not self._initial_feedback_verified:
                    observation = self.wait_observation()
                    self.event("stowed_teacher_first_complete_feedback", observation=observation["stamp"],
                               joints=[self.joints[name] for name in JOINTS + FINGERS])
                    self._initial_feedback_verified = True
                return super().wait_joint_goal(target, sim_duration)

        return ReadyTeacher

    with (patch.object(physical, "mount_physics", mount), patch.object(physical, "teacher_class", teacher)):
        adaptive.worker(root, key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run", "worker"))
    for field in ("source", "root", "fixture"):
        parser.add_argument("--" + field, type=lambda s: Path(s).resolve(), required=field == "root")
    parser.add_argument("--key")
    args = parser.parse_args()
    if args.command == "prepare":
        if args.source is None or args.fixture is None:
            parser.error("Preparation needs the previous stationary batch and simulator fixture")
        prepare(args.source, args.fixture, args.root)
    elif args.command == "worker":
        worker(args.root, args.key)
    else:
        with patch.object(batch, "__spec__", __spec__):
            batch.campaign(args.root)
