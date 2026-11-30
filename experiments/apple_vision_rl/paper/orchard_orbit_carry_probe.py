"""Find a native loaded path around the mounted shoulder instead of across its axis."""

import argparse
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from ..parked_scene import JOINTS
from . import orchard_cartesian_carry_probe as cart, orchard_min_turn_carry_probe as hold
from . import orchard_physical_pick as physical
from .approach_capture import fingerprints, require_hashes
from .joint_stations import save


WRIST_YAWS = (0., -.15, .15, -.28, .28)
RADII_M = (.14, .21, .27)
ELEVATION_M = (0., .045, -.03)
# Same original tray, with a 42 mm margin from the four inner walls.
SLOTS = ((-.028, .082, .36), (-.052, .060, .36), (-.088, .08, .38), (-.060, -.060, .38))
MAX_JOINT_PATH_RAD = np.pi


def orbit(start, end, shoulder, radius, uplift, direction):
    shoulder = np.asarray(shoulder)
    a, b = start[:2]-shoulder[:2], end[:2]-shoulder[:2]
    heading = float(np.arctan2(a[1], a[0]))
    delta = float(np.arctan2(b[1], b[0]))-heading
    delta = delta % (2*np.pi) if direction > 0 else -((-delta) % (2*np.pi))
    count = max(4, int(np.ceil(abs(delta)/.43)))
    points = []
    for idx, t in enumerate(np.linspace(0., 1., count+1)):
        h = heading+t*delta
        z = (1.-t)*start[2]+t*end[2]+uplift*np.sin(np.pi*t)
        points.append((np.r_[shoulder[:2]+radius*np.array([np.cos(h), np.sin(h)]), z],
                       (idx+1)/(count+2)))
    points.append((end, 1.))
    return points


def geometric(plant, initial_position, initial, attitude, points, delta):
    q, source, phase = initial.copy(), initial_position, 0.
    travel = np.zeros(len(q))
    for destination, goal_phase in points:
        count = max(1, int(np.ceil(np.linalg.norm(destination-source)/.027)))
        for t in np.linspace(0., 1., count+1)[1:]:
            rot = Rotation.from_rotvec([0., 0., ((1.-t)*phase+t*goal_phase)*delta])*attitude
            solved = plant.solve((1.-t)*source+t*destination, rot, q)
            step = np.abs(solved-q)
            if np.max(step) > .34:
                raise RuntimeError("The geometric path jumps to another arm branch")
            travel += step
            if np.max(travel) > MAX_JOINT_PATH_RAD:
                raise RuntimeError("The path winds a loaded joint too far")
            q = solved
        source, phase = destination, goal_phase
    return travel


def native(arm, plant, state, initial, attitude, points, delta):
    previous = initial.copy()
    total = np.zeros(len(initial))
    receipts, rotations = [], []
    for waypoint, phase in points:
        target = Rotation.from_rotvec([0., 0., phase*delta])*attitude
        path, state, details = cart.stage(arm, plant, state, waypoint, target, attitude)
        knots = np.asarray([previous, *(p.positions for p in path.points)])
        total += np.abs(np.diff(knots, axis=0)).sum(axis=0)
        previous = knots[-1]
        if np.max(total) > MAX_JOINT_PATH_RAD or sum(row["turn_rad"] for row in receipts) + details["turn_rad"] > hold.MAX_WRIST_PATH_RAD:
            raise RuntimeError("Full native path exceeds carried joint or wrist travel")
        receipts.append(details)
        rotations.append(target)
    return total, receipts, rotations


def carry(arm, model, plant, trace):
    from agribot_hil_apple.harvest import world_to_base

    if arm.report["harvested"]:
        raise ValueError("This physical tray-slot trial is for one apple in the original empty tray")
    hold.verify_retained(trace, model)
    seen, state = arm.wait_observation(), arm.state()
    initial = np.array([state.joint_state.position[state.joint_state.name.index(name)] for name in JOINTS])
    start, attitude = plant.pose(initial)
    actual = physical.same_fruit(seen, model)
    body = np.asarray(actual["socket_in_world"]) + Rotation.from_quat(actual["orientation_in_world"]).apply([0., 0., -.032])
    offset = attitude.inv().apply(world_to_base(body, seen["base_in_world"])-start)
    bearing = arm.fk(link="manipulator_link1").position
    center = [bearing.x, bearing.y, bearing.z]
    options, total_geometry = [], 0
    for i, yaw in product(range(len(SLOTS)), WRIST_YAWS):
        q = Rotation.from_rotvec([0., 0., yaw])*attitude
        end = np.asarray(SLOTS[i])-q.apply(offset)
        layouts = [((0., 0., 0), [(end, 1.)])]
        layouts += [((radius, rise, direction), orbit(start, end, center, radius, rise, direction))
                    for radius, rise, direction in product(RADII_M, ELEVATION_M, (1, -1))]
        for profile, points in layouts:
            total_geometry += 1
            try:
                travel = geometric(plant, start, initial, attitude, points, yaw)
            except (ValueError, RuntimeError):
                continue
            options.append((float(travel.max()), float(travel.sum()), i, yaw, profile, points))
        if len(options) >= 24:
            break
    refused, selected = [], None
    for _, _, i, yaw, profile, points in sorted(options, key=lambda o: o[:2])[:24]:
        try:
            travel, witness, rotations = native(arm, plant, state, initial, attitude, points, yaw)
        except (ValueError, RuntimeError, TimeoutError) as error:
            refused.append(dict(slot=SLOTS[i], yaw=yaw, hint=profile, reason=str(error)))
        else:
            selected = i, yaw, profile, points, rotations, travel, witness
            break
    if selected is None:
        arm.event("orbit_carry_refused", geometry_checks=total_geometry, geometry_candidates=len(options), native=refused,
                  start_tcp_m=start.tolist(), tray_body_offset_m=offset.tolist())
        raise RuntimeError("No checked loaded trajectory around the shoulder reaches an inner tray slot")
    i, yaw, profile, points, rotations, travel, witness = selected
    arm.event("orbit_carry_checked", model=model, slot=SLOTS[i], yaw=yaw, profile=profile, geometry_checks=total_geometry,
              native_joint_travel_rad=travel.tolist(), stages=witness, rejected=refused)
    retime = physical.retime

    def slow(*args, **kwargs):
        return retime(*args, **(kwargs | dict(speed=hold.CARRY_SPEED_M_S, rotation_rate=hold.CARRY_ROTATION_RAD_S)))

    actual_travel, actual_turn = np.zeros(6), 0.
    for index, ((waypoint, _), orient) in enumerate(zip(points, rotations, strict=True)):
        arm.wait_observation()
        hold.verify_retained(trace, model)
        current = np.array([arm.joints[n] for n in JOINTS])
        path, _, details = cart.stage(arm, plant, arm.state(), waypoint, orient, attitude)
        knots = np.array([current, *(p.positions for p in path.points)])
        actual_travel += np.abs(np.diff(knots, axis=0)).sum(axis=0)
        actual_turn += details["turn_rad"]
        if np.max(actual_travel) > MAX_JOINT_PATH_RAD or actual_turn > hold.MAX_WRIST_PATH_RAD:
            raise RuntimeError("Live loaded path exceeds the complete joint or wrist envelope")
        arm.event("orbit_carry_segment", model=model, index=index, **details)
        with patch.object(physical, "retime", slow):
            arm.execute(path)
        hold.verify_retained(trace, model)


def run(reference, bench, output):
    pins = fingerprints([Path(__file__), Path(cart.__file__), Path(hold.__file__), reference, bench])
    with patch.object(hold, "carry", carry):
        hold.run(reference, bench, output)
    require_hashes(pins)
    proof = output/"physical_carry_verified.json"
    save(output/"orbit_carry_verified.json", dict(inputs=pins|fingerprints([proof]), evidence=str(proof),
        scope="Verified physical transfer on one original parked expert replay; not VLA or route completion."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("reference", "bench", "output"):
        parser.add_argument("--"+option, type=lambda p: Path(p).resolve(), required=True)
    args = parser.parse_args()
    run(args.reference, args.bench, args.output)
