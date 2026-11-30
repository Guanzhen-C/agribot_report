"""Use witnessed zero-command wheel braking in the isolated full-orchard collector."""

import argparse
from collections import deque
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
from unittest.mock import patch

from . import full_orchard_axial_capture as axial, full_orchard_collect as collect
from . import orchard_four_wheel_brake as brake
from .approach_capture import fingerprints


SCHEMA = "original-orchard-zero-command-brake-v1"
BRACKET_SEC = .16


class WheelWitness:
    def __init__(self, stream):
        self.stream = stream
        self.rows = deque(maxlen=24)
        self.pending = ""

    def at_stop(self, stamp):
        while not self.rows or self.rows[-1]["sim_s"] < stamp+BRACKET_SEC:
            segment = self.stream.readline()
            if not segment:
                break
            self.pending += segment
            if not self.pending.endswith("\n"):
                break
            row = json.loads(self.pending)
            self.pending = ""
            if (not math.isfinite(row["sim_s"]) or row["enabled"] is not True or row["motor_ok"] is not True or
                    (self.rows and row["sim_s"] < self.rows[-1]["sim_s"])):
                raise RuntimeError("Private brake instrumentation is invalid")
            self.rows.append(row)
        near = [r for r in self.rows if abs(r["sim_s"]-stamp) <= BRACKET_SEC]
        if not near:
            raise RuntimeError("Missing wheel-brake evidence next to the measured stop")
        row = min(near, key=lambda r: abs(r["sim_s"]-stamp))
        if (not (row["drive_seen"] and row["front_brake"] and row["zero_cmd"]) or row["vx_cmd"] != 0. or
                row["fmax_nm"][:2] != [brake.FRONT_TORQUE_NM]*2 or row["target_radps"][:2] != [0., 0.]):
            raise RuntimeError("Measured stop does not have both front wheel brakes engaged")
        return row


def run(plan, wood, output, fixed_plugin, brake_plugin):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != (collect.DOMAIN, "1"):
        raise RuntimeError("Wheel braking is restricted to the private software collector")
    if not brake_plugin.is_file() or brake_plugin.name != "libapple_research_wheel_brake.so":
        raise ValueError("Expected the private zero-command ODE plugin")
    spec, _ = collect.load_plan(plan, allow_unloading=True)
    if not spec.get("teacher_hints"):
        raise ValueError("Require a sealed stock campaign pass")
    source = Path(brake.__file__).with_name("sim_wheel_brake")
    pins = fingerprints([Path(__file__), Path(brake.__file__), brake_plugin,
                         source/"CMakeLists.txt", source/"wheel_brake.cpp"])
    mount, checked_park, route, save = collect.add_fixed_parking, collect.checked_park, collect.collect_route, collect.save
    trace = output/brake.TRACE
    witnesses = []

    def mount_both(path, plugin):
        mount(path, plugin)
        brake.mount(path.parent, str(brake_plugin), brake.FRONT_TORQUE_NM, True)

    def collect_with_witness(engine, mission, *args, **kwargs):
        brake.witness_ready(mission, True)
        with trace.open() as stream:
            wheel = WheelWitness(stream)

            def witnessed_park(engine, mission, goal, review):
                observed = checked_park(engine, mission, goal, review)
                if goal is not None:
                    stamp = observed["drive_stamp_sec"]
                    evidence = wheel.at_stop(stamp)
                    if not witnesses or witnesses[-1]["stamp"] != stamp:
                        record = dict(stamp=stamp, requested_pose=goal, base_in_world=observed["base_in_world"],
                                      brake=evidence)
                        witnesses.append(record)
                        mission.event("collection_wheel_brake_witness", **record)
                return observed

            with patch.object(collect, "checked_park", witnessed_park):
                return route(engine, mission, *args, **kwargs)

    def signed_save(path, value):
        if path == output/"capture_protocol.json":
            value |= dict(braking=dict(schema=SCHEMA, front_torque_nm=brake.FRONT_TORQUE_NM, raw=str(trace)),
                          inputs=value["inputs"] | pins)
        if path == output/"verified_collection.json":
            if value["captures"] and not witnesses:
                raise RuntimeError("A complete braked capture needs stopped wheel evidence")
            value |= dict(braking_witnesses=witnesses, inputs=value["inputs"] | fingerprints([trace]))
        return save(path, value)

    with ExitStack() as scope:
        scope.enter_context(patch.object(collect, "add_fixed_parking", mount_both))
        scope.enter_context(patch.object(collect, "collect_route", collect_with_witness))
        scope.enter_context(patch.object(collect, "save", signed_save))
        axial.run(plan, wood, output, fixed_plugin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "wood", "output", "fixed-plugin", "brake-plugin"):
        parser.add_argument("--"+key, type=lambda value: Path(value).resolve(), required=True)
    args = parser.parse_args()
    run(args.plan, args.wood, args.output, args.fixed_plugin, args.brake_plugin)
