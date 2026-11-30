"""Use a bounded wrist pitch in the parked orchard trial when yaw-only carry fails."""

from itertools import product
import time
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation


def joint_lift(plant, start, end, attitude, max_turn, max_excursion):
    """Use joint continuity only to seed MoveIt; it is not a collision check."""
    if np.max(np.abs(end - start)) > np.pi:
        raise RuntimeError("Loaded move would wind a joint too far")
    rotations = Rotation.from_quat([plant.pose(q)[1].as_quat() for q in np.linspace(start, end, 49)])
    turn = float(np.sum((rotations[1:] * rotations[:-1].inv()).magnitude()))
    excursion = float(np.max((rotations * attitude.inv()).magnitude()))
    if turn > max_turn or excursion > max_excursion:
        raise RuntimeError("Loaded move would rotate the wrist too far")
    return (turn, excursion), np.linspace(start, end, 5)[1:]


def tray_rotations(max_angle, oblique):
    vectors = [(0., pitch, 0.) for pitch in (-.26, -.38, .26, .38)]
    if oblique:
        vectors.extend((r, p, 0.) for r, p in product((-.22, .22), repeat=2))
        for a, b in product((-.25, .25), (-.22, .22)):
            vectors.extend(((0., a, b), (a, 0., b)))
    return [vector for vector in vectors if np.linalg.norm(vector) <= max_angle]


def forecast_transfer(plant, joints, fruit_center, point, axis, approach, *, certify=None):
    """Check the reachable loaded joint branch using measured RGB-D geometry."""
    return forecast_options(plant, joints, fruit_center, point, axis, approach, certify=certify)[0]


def forecast_options(plant, joints, fruit_center, point, axis, approach, *, certify=None, limit=1):
    """Find a bounded set of release poses on the same loaded joint branch."""
    from experiments.apple_vision_rl.paper import orchard_min_turn_carry_probe as limits
    from experiments.apple_vision_rl.paper.orchard_physical_pick import traction_displacement

    xyz, attitude = plant.pose(joints)
    horizontal = approach - (approach @ axis) * axis
    norm = np.linalg.norm(horizontal)
    if norm < 1.e-8:
        raise RuntimeError("No horizontal withdrawal direction")
    pulled = xyz + traction_displacement(axis, approach, "axial")
    withdrawn = pulled - .050 * horizontal / norm - .030 * axis
    offset = attitude.inv().apply(fruit_center - point)
    try:
        departure = plant.solve(withdrawn, attitude, joints)
    except RuntimeError as error:
        raise RuntimeError("No bounded loaded withdrawal branch") from error
    if np.max(np.abs(departure - joints)) > np.pi:
        raise RuntimeError("The loaded withdrawal changes joint branch")
    slots = ((.005, 0., .46), (.005, .075, .42), (.005, -.075, .42),
             (-.035, 0., .49), (.005, 0., .55), (.005, 0., .58), (-.06, -.06, .38), (-.052, .06, .36))
    rotations = [(0., 0., 0.), (.25, 0., -.22), (-.25, 0., .22)]
    rotations += [v for v in tray_rotations(limits.MAX_TILT_FROM_CLOSE_RAD, True) if v not in rotations]
    options = product(slots, rotations)
    deadline = None
    if certify is not None:
        side = 1. if xyz[1] >= 0. else -1.
        low = [(x, side*y, z) for z in (.39, .43, .46) for x, y in
               ((-.035, 0.), (.005, .04), (-.055, .055), (.005, .075), (-.035, .075))]
        preferred = tuple(dict.fromkeys([(0., -.25, -.22), (0., .25, .22),
                                          (-.25, 0., .22), (.25, 0., -.22), *rotations]))
        options = product(low, preferred)
        deadline = time.monotonic() + 8.
    accepted = []
    for slot, vector in options:
        if deadline is not None and time.monotonic() >= deadline:
            break
        orient = Rotation.from_rotvec(vector) * attitude
        try:
            end = plant.solve(np.asarray(slot) - orient.apply(offset), orient, departure)
            cost, _ = joint_lift(plant, departure, end, attitude, limits.MAX_WRIST_PATH_RAD,
                                limits.MAX_TILT_FROM_CLOSE_RAD)
            if certify is not None:
                certify(departure, end, attitude)
        except (RuntimeError, TimeoutError):
            continue
        accepted.append({"slot": slot, "rotvec_rad": vector, "joint_lift_turn_rad": cost[0],
                         "checked_with_moveit": certify is not None})
        if len(accepted) >= limit:
            break
    if accepted:
        return accepted
    raise RuntimeError("No bounded wrist attitude forecasts a path to the tray")


def certify_forecast(arm, start, end, attitude):
    """Check the loaded path before closing, at the predicted withdrawal pose."""
    from agribot_hil_apple.harvest import JOINTS
    from experiments.apple_vision_rl.paper import orchard_min_turn_carry_probe as hold
    from moveit_msgs.srv import GetStateValidity

    fingers = [.00165, .00165]
    start_state, goal_state = arm.state([*start, *fingers]), arm.state([*end, *fingers])
    for state in (start_state, goal_state):
        request = GetStateValidity.Request(robot_state=state, group_name="arm")
        if not arm.call("/check_state_validity", GetStateValidity, request).valid:
            raise RuntimeError("The forecast state intersects the orchard collision scene")
    motion = arm.plan(start_state, goal_state, planning_time=.42, planning_attempts=1, retries=1)
    if list(motion.joint_names) != JOINTS or len(motion.points) < 2:
        raise RuntimeError("The forecast did not return a loaded arm path")
    knots = np.array([start, *(point.positions for point in motion.points)])
    if np.max(np.abs(np.diff(knots, axis=0)).sum(axis=0)) > np.pi:
        raise RuntimeError("The forecast path would wind a loaded joint")
    hold.check_rotation(arm.plant, motion, attitude)


def carry_without_replanning(arm, model, trace, offset, metrics, hints=(), *, speed=None, prefer_forecast=False):
    """Certify a short list of loaded routes, then stream the certified samples."""
    from agribot_hil_apple.harvest import FINGERS, JOINTS, pose, resample
    from experiments.apple_vision_rl.paper import orchard_min_turn_carry_probe as hold
    from experiments.apple_vision_rl.paper.orchard_physical_pick import retime
    from moveit_msgs.srv import GetStateValidity

    hold.verify_retained(trace, model)
    began = time.monotonic()
    state = arm.state()
    q = np.array([arm.joints[name] for name in JOINTS])
    fingers = [arm.joints[name] for name in FINGERS]
    xyz, attitude = arm.plant.pose(q)
    side = 1. if xyz[1] >= 0. else -1.
    pitch = (0., -.26, 0.)
    flipped = (0., .26, 0.)
    common = [((-.035, 0., .49), pitch), ((.005, .075 * side, .49), pitch),
              ((.005, .075 * side, .46), flipped), ((.005, .075 * side, .49), flipped),
              ((.010, .090 * side, .36), (0., 0., 0.)),
              ((-.06, .06 * side, .38), (0., 0., .28 * side)),
              ((.005, 0., .46), flipped), ((.005, .075 * side, .52), pitch),
              ((.005, -.075 * side, .49), pitch)]
    forecast = metrics.get("pre_close_transfer_forecast")
    guesses = [(tuple(h[:3]), tuple(h[3:])) for h in hints]
    guesses.extend(((x, y, z+d), vector) for ((x, y, z), vector) in tuple(guesses) for d in (.025, .05))
    guesses.extend(common)
    if forecast:
        predicted = tuple(forecast["slot"]), tuple(forecast["rotvec_rad"])
        if prefer_forecast:
            guesses.insert(0, predicted)
        else:
            guesses.append(predicted)
    candidates = dict.fromkeys(guesses)
    refusals = []

    def certify(targets, *, cartesian=None):
        start, previous = state, q
        angular, total = 0., np.zeros_like(q)
        paths, records = [], []
        for target in targets:
            remaining = 3. - (time.monotonic() - began)
            if remaining < .08:
                raise TimeoutError("Loaded transfer planning budget expired")
            if cartesian is None:
                motion = arm.plan(start, arm.state([*target, *fingers]),
                                  planning_time=min(.32, remaining), planning_attempts=1, retries=1)
            else:
                goal, rotation = cartesian
                motion = arm.cartesian(start, pose(goal, rotation.as_quat()))
            if list(motion.joint_names) != JOINTS or len(motion.points) < 2:
                raise RuntimeError("Unusable loaded joint path")
            knots = np.array([previous, *(point.positions for point in motion.points)])
            if cartesian is not None:
                landed, attitude_at_end = arm.plant.pose(knots[-1])
                if np.linalg.norm(landed-goal) > .004 or (attitude_at_end*rotation.inv()).magnitude() > .015:
                    raise RuntimeError("Loaded Cartesian path misses the tray pose")
                target = knots[-1]
            steps = np.abs(np.diff(knots, axis=0))
            total += steps.sum(axis=0)
            if np.max(steps) > .2 or np.max(total) > np.pi or np.max(np.abs(knots[-1] - target)) > .006:
                raise RuntimeError("Loaded joint path misses a checkpoint or exceeds travel limits")
            turn, excursion = hold.check_rotation(arm.plant, motion, attitude)
            angular += turn
            if angular > hold.MAX_WRIST_PATH_RAD:
                raise RuntimeError("Loaded path exceeds cumulative wrist travel")
            records.append(dict(turn_rad=turn, excursion_rad=excursion, native_points=len(motion.points)))
            paths.append(motion)
            previous = knots[-1]
            start = arm.state([*previous, *fingers])
        return paths, records

    selected = None
    for slot, vector in candidates:
        if time.monotonic() - began >= 2.90:
            break
        rotation = Rotation.from_rotvec(vector) * attitude
        goal = np.asarray(slot) - rotation.apply(offset)
        try:
            selected = certify([None], cartesian=(goal, rotation))
            break
        except (RuntimeError, TimeoutError):
            pass
        try:
            end = arm.plant.solve(goal, rotation, q)
            validity = GetStateValidity.Request(robot_state=arm.state([*end, *fingers]), group_name="arm")
            if not arm.call("/check_state_validity", GetStateValidity, validity).valid:
                raise RuntimeError("Tray endpoint is in collision")
            try:
                selected = certify([end])
            except RuntimeError:
                _, waypoints = joint_lift(arm.plant, q, end, attitude, hold.MAX_WRIST_PATH_RAD,
                                          hold.MAX_TILT_FROM_CLOSE_RAD)
                selected = certify(waypoints)
            break
        except (RuntimeError, TimeoutError) as error:
            refusals.append(dict(slot=slot, rotvec_rad=vector, reason=str(error)))
    metrics["loaded_planning"] = dict(wall_s=time.monotonic()-began, refusals=refusals)
    if selected is None:
        raise RuntimeError("No short, collision-checked loaded transfer reached the tray")

    paths, certificate = selected
    speed = hold.CARRY_SPEED_M_S if speed is None else speed
    rotation_rate = hold.CARRY_ROTATION_RAD_S * speed / hold.CARRY_SPEED_M_S
    batches = [retime(path, resample, arm.plant.pose, speed=speed, rotation_rate=rotation_rate) for path in paths]
    positions = batches[0][0].tolist()
    delays = batches[0][1].tolist()
    for samples, intervals, _, _ in batches[1:]:
        if np.max(np.abs(samples[0] - positions[-1])) > .001:
            raise RuntimeError("Consecutive certified loaded paths do not share a start")
        delays[-1] = float(intervals[0])
        delays.extend(intervals[1:])
        positions.extend(samples[1:])
    live = np.array([arm.joints[name] for name in JOINTS])
    if np.max(np.abs(live - positions[0])) > .003:
        raise RuntimeError("The loaded arm moved after transfer certification")
    hold.verify_retained(trace, model)
    metrics["carry"] = dict(slot=slot, rotvec_rad=vector, route="certified_stream",
                            segments=len(paths), certificate=certificate, speed_limit_m_s=speed)
    if forecast and "agent_delivery_id" in forecast:
        metrics["carry"].update(agent_delivery_id=forecast["agent_delivery_id"],
                                matched_agent_plan=(tuple(slot) == tuple(forecast["slot"])
                                                    and tuple(vector) == tuple(forecast["rotvec_rad"])))
    arm.send_samples(JOINTS, positions, delays)
    arm.wait_joint_goal(dict(zip(JOINTS, positions[-1], strict=True)), sum(delays)+.15)
    hold.verify_retained(trace, model)


def pitched_tray(arm, model, trace, offset, metrics, *, oblique=False):
    from agribot_hil_apple.harvest import FINGERS, JOINTS
    from moveit_msgs.srv import GetStateValidity
    from experiments.apple_vision_rl.paper import orchard_physical_pick as fixture
    from experiments.apple_vision_rl.paper import orchard_min_turn_carry_probe as hold
    from experiments.orbot_baseline.run import tool_pose

    hold.verify_retained(trace, model)
    _, attitude = tool_pose(arm)
    live_state = arm.state()
    q = np.array([arm.joints[name] for name in JOINTS])
    fingers = [arm.joints[name] for name in FINGERS]
    slots = [(x, y, z) for z in (.38, .42, .46, .49, .52, .55, .58)
             for x, y in ((.005, 0.), (-.035, 0.), (.005, .075), (.005, -.075))]
    receipts = metrics["pitched_carry"] = {"geometry_candidates": 0, "goal_refusals": [], "native_refusals": []}
    options = []
    for slot, vector in product(slots, tray_rotations(hold.MAX_TILT_FROM_CLOSE_RAD, oblique)):
        rot = Rotation.from_rotvec(vector) * attitude
        point = np.asarray(slot) - rot.apply(offset)
        try:
            end = arm.plant.solve(point, rot, q)
            cost, knots = joint_lift(arm.plant, q, end, attitude, hold.MAX_WRIST_PATH_RAD, hold.MAX_TILT_FROM_CLOSE_RAD)
        except RuntimeError:
            continue
        options.append((cost, slot, vector, knots))
    receipts["geometry_candidates"] = len(options)

    def checked(state, goal, previous, total):
        fingers = [state.joint_state.position[state.joint_state.name.index(n)] for n in FINGERS]
        motion = arm.plan(state, arm.state([*goal, *fingers]))
        if list(motion.joint_names) != JOINTS or not motion.points:
            raise RuntimeError("Unusable loaded joint path")
        knots = np.array([previous, *(p.positions for p in motion.points)])
        steps = np.abs(np.diff(knots, axis=0))
        total += steps.sum(axis=0)
        if np.max(steps) > .2 or np.max(total) > np.pi or np.max(np.abs(knots[-1] - goal)) > .006:
            raise RuntimeError("Loaded joint path misses a checkpoint or exceeds travel limits")
        turn, excursion = hold.check_rotation(arm.plant, motion, attitude)
        record = dict(turn_rad=turn, excursion_rad=excursion, native_points=len(motion.points))
        return motion, arm.state([*knots[-1], *fingers]), record, knots[-1]

    selected = None
    for _, slot, vector, targets in sorted(options, key=lambda row: (
            bool(row[2][0] or row[2][2]), row[1][2], *row[0])):
        pitch = vector[1]
        state, previous, total = live_state, q, np.zeros_like(q)
        certificate = []
        goal = GetStateValidity.Request(robot_state=arm.state([*targets[-1], *fingers]), group_name="arm")
        valid = arm.call("/check_state_validity", GetStateValidity, goal)
        if not valid.valid:
            pairs = sorted({(c.contact_body_1, c.contact_body_2) for c in valid.contacts})
            receipts["goal_refusals"].append(dict(slot=slot, pitch_rad=pitch, rotvec_rad=vector, contacts=pairs))
            continue
        try:
            for goal in targets:
                _, state, record, previous = checked(state, goal, previous, total)
                certificate.append(record)
            if sum(rec["turn_rad"] for rec in certificate) > hold.MAX_WRIST_PATH_RAD:
                raise RuntimeError("Loaded pitch path exceeds cumulative wrist travel")
        except (RuntimeError, TimeoutError) as error:
            receipts["native_refusals"].append(dict(slot=slot, pitch_rad=pitch, rotvec_rad=vector,
                                                    reached=len(certificate), reason=str(error)))
            if len(receipts["native_refusals"]) >= 12:
                break
            continue
        selected = targets
        metrics["carry"] = dict(slot=slot, pitch_rad=pitch, rotvec_rad=vector,
                                route="joint_lift", segments=len(targets), certificate=certificate)
        break
    if selected is None:
        raise RuntimeError("No complete collision-checked pitch transfer to the tray")

    retime = fixture.retime

    def slow(*args, **kwargs):
        return retime(*args, **(kwargs | dict(speed=hold.CARRY_SPEED_M_S, rotation_rate=hold.CARRY_ROTATION_RAD_S)))

    total, turn = np.zeros_like(q), 0.
    for goal in selected:
        hold.verify_retained(trace, model)
        previous = np.array([arm.joints[name] for name in JOINTS])
        motion, _, record, _ = checked(arm.state(), goal, previous, total)
        turn += record["turn_rad"]
        if turn > hold.MAX_WRIST_PATH_RAD:
            raise RuntimeError("Live pitch path exceeds cumulative wrist travel")
        with patch.object(fixture, "retime", slow):
            arm.execute(motion)
        hold.verify_retained(trace, model)
