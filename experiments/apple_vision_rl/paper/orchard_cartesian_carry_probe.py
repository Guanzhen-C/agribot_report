"""Test a bounded Cartesian carry after physical detachment in the original orchard."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from ..parked_scene import FINGERS, JOINTS
from . import orchard_min_turn_carry_probe as hold, orchard_physical_pick as physical
from .approach_capture import fingerprints, require_hashes
from .joint_stations import save


LIFT_M = (.07, .13, .19)
SIDE_M = (.08, -.08)
SEED_YAW = (0., -.15, .15, -.28, .28)
MAX_CEILING_M = .89
END_POSITION_M, END_ORIENTATION_RAD = .0025, .014


def routes(start, end):
    yield "direct", [end]
    z = max(start[2], end[2])
    for lift in LIFT_M:
        if z+lift > MAX_CEILING_M:
            continue
        a, b = start.copy(), end.copy()
        a[2] = b[2] = z+lift
        yield f"lift_{lift:.2f}", [a, b, end]
    delta = end[:2]-start[:2]
    horizontal = float(np.linalg.norm(delta))
    if horizontal < .04 or z+LIFT_M[1] > MAX_CEILING_M:
        return
    normal = np.array([-delta[1], delta[0]])/horizontal
    for side in SIDE_M:
        a, b = start.copy(), end.copy()
        a[2] = b[2] = z+LIFT_M[1]
        elbow = .5*(a+b)
        elbow[:2] += side*normal
        yield f"bypass_{side:+.2f}", [a, elbow, b, end]


def stage(arm, plant, state, waypoint, rotation, initial_attitude):
    from agribot_hil_apple.harvest import pose

    motion = arm.cartesian(state, pose(waypoint, rotation.as_quat()))
    if list(motion.joint_names) != JOINTS or len(motion.points) < 2:
        raise RuntimeError("Unusable mounted-arm Cartesian path")
    endpoint = motion.points[-1].positions
    p, q = plant.pose(endpoint)
    miss = float(np.linalg.norm(p-waypoint))
    error = float((q*rotation.inv()).magnitude())
    if miss > END_POSITION_M or error > END_ORIENTATION_RAD:
        raise RuntimeError(f"Cartesian endpoint not reached: {miss:.4f} m, {error:.3f} rad")
    turn, excursion = hold.check_rotation(plant, motion, initial_attitude)
    next_joints = list(endpoint)+[state.joint_state.position[state.joint_state.name.index(j)] for j in FINGERS]
    return motion, arm.state(next_joints), dict(turn_rad=turn, excursion_rad=excursion, position_error_m=miss,
                                               orientation_error_rad=error, native_points=len(motion.points))


def carry(arm, model, plant, trace):
    from agribot_hil_apple.harvest import world_to_base

    hold.verify_retained(trace, model)
    seen = arm.wait_observation()
    fruit = physical.same_fruit(seen, model)
    start = arm.state()
    tcp = arm.fk(start)
    initial = np.array([tcp.position.x, tcp.position.y, tcp.position.z])
    attitude = Rotation.from_quat([tcp.orientation.x, tcp.orientation.y, tcp.orientation.z, tcp.orientation.w])
    world_body = np.asarray(fruit["socket_in_world"]) + Rotation.from_quat(fruit["orientation_in_world"]).apply([0., 0., -.032])
    offset = attitude.inv().apply(world_to_base(world_body, seen["base_in_world"])-initial)
    slot = np.array([-.06, -.08+.08*len(arm.report["harvested"]), .38])
    failures, selected = [], None
    for yaw in SEED_YAW:
        final_attitude = Rotation.from_rotvec([0., 0., yaw])*attitude
        finish = slot-final_attitude.apply(offset)
        for name, waypoints in routes(initial, finish):
            state, checked, orientations = start, [], []
            try:
                for idx, waypoint in enumerate(waypoints):
                    orient = attitude if idx == 0 and len(waypoints) > 1 else final_attitude
                    _, state, witness = stage(arm, plant, state, waypoint, orient, attitude)
                    checked.append(witness)
                    orientations.append(orient)
                if sum(s["turn_rad"] for s in checked) > hold.MAX_WRIST_PATH_RAD:
                    raise RuntimeError("Cartesian path exceeds the total loaded wrist-turn limit")
            except (RuntimeError, TimeoutError) as error:
                failures.append(dict(route=name, yaw_rad=yaw, reached=len(checked), error=str(error)))
            else:
                selected = (name, yaw, waypoints, orientations, checked)
                break
        if selected is not None:
            break
    if selected is None:
        arm.event("cartesian_carry_refused", model=model, candidates=failures)
        raise RuntimeError("No complete native Cartesian route preserves the loaded wrist")
    name, yaw, waypoints, orientations, planned = selected
    arm.event("cartesian_carry_checked", model=model, route=name, yaw_rad=yaw,
              waypoints=[p.tolist() for p in waypoints], witnesses=planned, refusals=failures)
    hold.verify_retained(trace, model)
    wrist_travel = 0.
    retime = physical.retime

    def slow(*args, **kwargs):
        return retime(*args, **(kwargs | dict(speed=hold.CARRY_SPEED_M_S, rotation_rate=hold.CARRY_ROTATION_RAD_S)))

    for index, (waypoint, orientation) in enumerate(zip(waypoints, orientations, strict=True)):
        arm.wait_observation()
        hold.verify_retained(trace, model)
        path, _, witness = stage(arm, plant, arm.state(), waypoint, orientation, attitude)
        wrist_travel += witness["turn_rad"]
        if wrist_travel > hold.MAX_WRIST_PATH_RAD:
            raise RuntimeError("Measured replanning exceeds the complete loaded wrist-turn limit")
        arm.event("cartesian_carry_segment", model=model, index=index, **witness)
        with patch.object(physical, "retime", slow):
            arm.execute(path)
        hold.verify_retained(trace, model)


def run(reference, bench, output):
    pins = fingerprints([Path(__file__), Path(hold.__file__), Path(physical.__file__), reference, bench])
    with patch.object(hold, "carry", carry):
        hold.run(reference, bench, output)
    require_hashes(pins)
    proof = output/"physical_carry_verified.json"
    save(output/"cartesian_carry_verified.json", dict(inputs=pins | fingerprints([proof]),
        physical_carry=str(proof), scope="Original parked teacher: detachment, checked carry and genuine tray custody."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("reference", "bench", "output"):
        parser.add_argument("--"+option, type=lambda p: Path(p).resolve(), required=True)
    args = parser.parse_args()
    run(args.reference, args.bench, args.output)
