"""Keep the actual physical stem grip through a low-rotation native tray motion."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_arm_clock_grip_probe as probe, orchard_physical_pick as physical
from .approach_capture import fingerprints, require_hashes
from .joint_stations import save


ANGLES_RAD = (0., -.15, .15, -.28, .28)
MAX_WRIST_PATH_RAD = .85
MAX_TILT_FROM_CLOSE_RAD = .42
CARRY_SPEED_M_S = .055
CARRY_ROTATION_RAD_S = .28


def trace_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.endswith("\n")]


def verify_retained(trace, model):
    rows = [r for r in trace_rows(trace) if r.get("fruit") == model]
    broken, = [r for r in rows if r["event"] == "break"]
    loss = next((r for r in rows if r["event"] in ("opened_grip", "grip_slipped") and r["sim_s"] > broken["sim_s"]), None)
    if loss is not None:
        raise RuntimeError(f"The actual grip was lost before intentional release at {loss['sim_s']:.3f} s")


def check_rotation(plant, trajectory, reference):
    poses = [plant.pose(p.positions)[1] for p in trajectory.points]
    if len(poses) < 2:
        raise RuntimeError("Native carry planning returned no movement")
    travel = sum(float((b*a.inv()).magnitude()) for a,b in zip(poses, poses[1:]))
    maximum = max(float((x*reference.inv()).magnitude()) for x in poses)
    if travel > MAX_WRIST_PATH_RAD or maximum > MAX_TILT_FROM_CLOSE_RAD:
        raise RuntimeError(f"Native path turns the loaded wrist too far: {travel:.3f}, {maximum:.3f} rad")
    return travel, maximum


def carry(arm, model, plant, trace):
    from agribot_hil_apple.harvest import world_to_base

    verify_retained(trace, model)
    seen = arm.wait_observation()
    fruit = physical.same_fruit(seen, model)
    start, tcp = arm.state(), arm.fk()
    xyz = np.array([tcp.position.x, tcp.position.y, tcp.position.z])
    attitude = Rotation.from_quat([tcp.orientation.x, tcp.orientation.y, tcp.orientation.z, tcp.orientation.w])
    body = np.asarray(fruit["socket_in_world"]) + Rotation.from_quat(fruit["orientation_in_world"]).apply([0., 0., -.032])
    local_offset = attitude.inv().apply(world_to_base(body, seen["base_in_world"]) - xyz)
    slot = np.array([-.06, -.08+.08*len(arm.report["harvested"]), .38])
    options, failures = [], []
    for yaw in ANGLES_RAD:
        q = Rotation.from_rotvec([0., 0., yaw])*attitude
        try:
            goal = arm.ik(slot-q.apply(local_offset), q.as_quat(), start)
            path = arm.plan(start, goal)
            travel, maximum = check_rotation(plant, path, attitude)
        except RuntimeError as error:
            failures.append(dict(yaw_rad=yaw, reason=str(error)))
        else:
            options.append((travel, abs(yaw), maximum, yaw, path))
            if travel < .23:
                break
    if not options:
        arm.event("low_turn_tray_refused", model=model, rejections=failures)
        raise RuntimeError("No collision-checked tray motion preserves the load's starting wrist attitude")
    travel, _, maximum, yaw, path = min(options, key=lambda item: item[:3])
    arm.event("low_turn_tray_checked", model=model, wrist_travel_rad=travel, maximum_from_hold_rad=maximum,
              target_yaw_adjustment_rad=yaw, rejections=failures)
    retime = physical.retime

    def slow_route(*args, **kwargs):
        return retime(*args, **(kwargs | dict(speed=CARRY_SPEED_M_S, rotation_rate=CARRY_ROTATION_RAD_S)))

    with patch.object(physical, "retime", slow_route):
        arm.execute(path)
    verify_retained(trace, model)


def run(reference, bench, output):
    make = physical.teacher_class
    trace = output/"stem_trace.jsonl"
    evidence = fingerprints([Path(__file__), Path(probe.__file__), Path(physical.__file__), reference, bench])

    def teacher(engine, plant):
        class CarryTeacher(make(engine, plant)):
            def move_to_tray(self, model):
                carry(self, model, plant, trace)
                self._carry_verified_to_open = model

            def fingers(self, opening):
                model = getattr(self, "_carry_verified_to_open", None)
                if model is not None:
                    verify_retained(trace, model)
                    self.event("intentional_tray_release_command", model=model, opening_m=float(opening)*2.)
                    self._carry_verified_to_open = None
                return super().fingers(opening)

        return CarryTeacher

    with patch.object(physical, "teacher_class", teacher):
        probe.run(reference, bench, output)
    require_hashes(evidence)
    completed = physical.read(output/"physical_pick.json")
    events = physical.read(output/"harvest.json")["events"]
    release, = [r for r in events if r["event"] == "intentional_tray_release_command"]
    if completed["opening"]["sim_s"] < release["sim_time"] or len(completed["tray_positions"]) != 5:
        raise RuntimeError("Tray custody is not causal with the deliberate opening command")
    save(output/"physical_carry_verified.json", dict(inputs=evidence | fingerprints([
        output/"physical_pick.json", output/"arm_clock_grip_probe.json", trace]), site=completed["site"],
        release=release, tray_witnesses=completed["tray_positions"],
        scope="Software-only original parked teacher; not a full-route or learned policy result."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "bench", "output"):
        parser.add_argument("--"+name, type=lambda p: Path(p).resolve(), required=True)
    args = parser.parse_args()
    run(args.reference, args.bench, args.output)
