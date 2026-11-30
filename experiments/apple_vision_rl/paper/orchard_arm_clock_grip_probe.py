"""Qualify the high-rate parked actuator on an unchanged, witnessed stock fruit."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..capture_continuous_chunk import stamp_ns
from ..parked_scene import FINGERS, JOINTS
from . import full_orchard_retimed_capture as retimed, full_orchard_retimed_header_capture as headers
from . import orchard_physical_pick as physical, orchard_stem_twist_teacher as twist
from .approach_capture import fingerprints, require_hashes
from .full_orchard_retimed_final import LONG_HOLD_S
from .joint_stations import save
from .orchard_arm_clock_replay import clock_plugin, insert_clock, patched_arm_clock


def run(reference, bench, output):
    import full_local as engine

    staged, make = physical.mount_physics, physical.teacher_class
    site = physical.witnessed_reference(reference, bench)["site"]
    pins = fingerprints([Path(__file__), Path(twist.__file__), Path(headers.__file__), clock_plugin(), reference, bench])

    def mount(scene, plugin, trace, stiffness):
        staged(scene, plugin, trace, stiffness)
        insert_clock(scene, clock_plugin())

    def teacher(stack_engine, plant):
        class WitnessedTeacher(make(stack_engine, plant)):
            retimed_source_frames = None
            task_manifest = {"paper_target_site": site}

            def close_on_stem(self, model):
                self.retimed_source_frames = headers.SourceFrames(model)
                try:
                    beginning = super().close_on_stem(model)
                    with patch.object(retimed, "HOLD_S", LONG_HOLD_S):
                        headers.witness(self, model, beginning, plant, output)
                    return beginning
                finally:
                    self.retimed_source_frames = None

            def contact(self, side, message):
                super().contact(side, message)
                if (frames := self.retimed_source_frames) is not None:
                    pairs = [(state.collision1_name, state.collision2_name) for state in message.states]
                    frames.add(frames.pads[side], stamp_ns(message), pairs)

            def receive_joints(self, message):
                super().receive_joints(message)
                frames = self.retimed_source_frames
                if frames is None:
                    return
                ordered = dict(zip(message.name, message.position))
                if all(name in ordered for name in JOINTS+FINGERS):
                    q = [ordered[name] for name in JOINTS+FINGERS]
                    if np.isfinite(q).all():
                        frames.add(frames.joints, stamp_ns(message), self.joint_receipt, q)

        return WitnessedTeacher

    try:
        with (patched_arm_clock(engine), patch.object(physical, "mount_physics", mount),
              patch.object(physical, "teacher_class", teacher)):
            twist.run(reference, bench, output)
    finally:
        if output.exists():
            require_hashes(pins)
            recorded = [output/name for name in ("isolated_arm_clock.json", "isolated_arm_servo_period.json",
                "retimed_dwell.jsonl", headers.RAW_NAME, "stem_trace.jsonl", "twist_verified.json") if (output/name).is_file()]
            save(output/"arm_clock_grip_probe.json", dict(inputs=pins | fingerprints(recorded),
                source_reference=str(reference), confirmed_hold=(output/"retimed_dwell.jsonl").is_file(),
                physical_pick=(output/"twist_verified.json").is_file(),
                scope="Isolated stationary teacher qualification, not a VLA result or a full route."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("reference", "bench", "output"):
        parser.add_argument("--"+field, type=lambda raw: Path(raw).resolve(), required=True)
    args = parser.parse_args()
    run(args.reference, args.bench, args.output)
