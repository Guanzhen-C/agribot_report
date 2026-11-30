"""Retry original independently planned poses on a witnessed stationary Gazebo fixture."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import orchard_new_station_collection as frontier
from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import FIXED_PARKING_LIBRARY, add_fixed_parking
from .joint_stations import read, save
from .orchard_mobile_reserved_parking import fixed


def prepare(previous, fixture, out):
    source = previous / "protocol.json"
    config = read(source)
    if config["schema"] != frontier.SCHEMA or fixture.name != FIXED_PARKING_LIBRARY:
        raise ValueError("Expected original native station protocol and research parking fixture")
    pins = config["inputs"] | fingerprints([source, fixture, Path(__file__), Path(fixed.__code__.co_filename),
        Path(add_fixed_parking.__code__.co_filename)])
    require_hashes(pins)
    cases = []
    for case in config["tasks"]:
        status = previous / "results" / (case["key"] + ".json")
        if status.is_file():
            resolved = read(status)
            if resolved["case"] != case:
                raise ValueError("Previous receipt does not belong to the registered station")
            if resolved["verified"]:
                continue
            pins.update(fingerprints([status]))
        cases.append(case)
    if not cases:
        raise ValueError("No unresolved original stations")
    out.mkdir(parents=True, exist_ok=False)
    save(out / "protocol.json", config | dict(tasks=cases, inputs=pins, fixture=str(fixture),
        scope="Same original poses with a fixed parked base, verified by native odometry; record arm-only demonstrations."))


def worker(root, key):
    frontier.assert_scope()
    config = read(root / "protocol.json")
    require_hashes(config["inputs"])
    fixture = Path(config["fixture"])
    plant_trial = frontier.run_parked

    def run(reference, bench, output, mode):
        mount_physics, teacher_class = frontier.physical.mount_physics, frontier.physical.teacher_class

        def mount(scene, plugin, trace, stiffness):
            mount_physics(scene, plugin, trace, stiffness)
            add_fixed_parking(scene / "world.sdf", fixture)

        def teacher(*args):
            class ParkedTeacher(teacher_class(*args)):
                parking_fixture = fixed

            return ParkedTeacher

        with (patch.object(frontier.physical, "mount_physics", mount),
              patch.object(frontier.physical, "teacher_class", teacher)):
            plant_trial(reference, bench, output, mode)

    with patch.object(frontier, "run_parked", run):
        frontier.worker(root, key)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "run", "worker"))
    for field in ("source", "fixture", "root"):
        p.add_argument("--" + field, type=lambda s: Path(s).resolve(), required=field == "root")
    p.add_argument("--key")
    a = p.parse_args()
    if a.command == "prepare":
        if a.source is None or a.fixture is None:
            p.error("Preparation needs both the original campaign and the research fixture")
        prepare(a.source, a.fixture, a.root)
    elif a.command == "worker":
        worker(a.root, a.key)
    else:
        with patch.object(frontier.batch, "__spec__", __spec__):
            frontier.batch.campaign(a.root)
