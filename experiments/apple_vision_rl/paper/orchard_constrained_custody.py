"""Test native orientation-constrained transport after a real original stem breaks."""

import argparse
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from ..parked_scene import FINGERS, JOINTS
from . import continuous_loaded_carry as loaded, orchard_fixed_station_retry as fixed
from . import orchard_min_turn_carry_probe as hold, orchard_new_station_collection as frontier
from . import orchard_orbit_carry_probe as orbit
from .approach_capture import fingerprints, require_hashes
from .continuous_orchard_live import limits
from .joint_stations import read, save


DOMAIN = "97"
MAX_PER_AXIS_RAD = .235  # The simultaneous three-axis bound is below the original .42 rad limit.
ROTATIONS = ((0., 0., 0.), (0., 0., -.18), (0., 0., .18), (.16, 0., 0.), (-.16, 0., 0.),
             (0., .16, 0.), (0., -.16, 0.), (.10, .10, .13), (-.10, -.10, -.13))
MAX_STEP_RAD = .037


def sample_native(plant, trajectory, start):
    if list(trajectory.joint_names) != JOINTS or not trajectory.points:
        raise RuntimeError("Native loaded plan must contain the six mounted arm joints")
    knots = np.asarray([p.positions for p in trajectory.points])
    if (knots.shape[1:] != (6,) or not np.isfinite(knots).all() or
            np.max(abs(knots[0]-start)) > .004 or np.any(knots < plant.lower) or np.any(knots > plant.upper)):
        raise RuntimeError("Native loaded path does not start at the measured in-range attitude")
    knots = np.vstack((start, knots))
    steps = np.abs(np.diff(knots, axis=0))
    if np.max(steps.sum(axis=0)) > orbit.MAX_JOINT_PATH_RAD:
        raise RuntimeError("Native orientation-constrained plan winds a loaded joint")
    samples = [start.copy()]
    for i, (a, b) in enumerate(zip(knots, knots[1:])):
        n = int(np.ceil(steps[i].max() / MAX_STEP_RAD))
        for f in np.linspace(0., 1., n+1)[1:]:
            samples.append((1.-f)*a+f*b)
    if len(samples) < 2:
        raise RuntimeError("Native loaded path is stationary")
    pairs = [plant.pose(q) for q in samples]
    return np.asarray(samples), np.asarray([p for p, _ in pairs]), [r for _, r in pairs]


def request_plan(arm, state, goals, attitude):
    from geometry_msgs.msg import Quaternion
    from moveit_msgs.msg import Constraints, JointConstraint, OrientationConstraint
    from moveit_msgs.srv import GetMotionPlan

    req = GetMotionPlan.Request()
    motion = req.motion_plan_request
    motion.group_name, motion.pipeline_id, motion.planner_id = "arm", "ompl", "RRTConnectkConfigDefault"
    motion.start_state = state
    motion.allowed_planning_time, motion.num_planning_attempts = 4., 2
    motion.max_velocity_scaling_factor = motion.max_acceleration_scaling_factor = .65
    cone = OrientationConstraint(link_name="manipulator_tcp", orientation=Quaternion(*attitude.as_quat().tolist()),
        absolute_x_axis_tolerance=MAX_PER_AXIS_RAD, absolute_y_axis_tolerance=MAX_PER_AXIS_RAD,
        absolute_z_axis_tolerance=MAX_PER_AXIS_RAD, weight=1., parameterization=OrientationConstraint.ROTATION_VECTOR)
    cone.header.frame_id = "base_link"
    motion.path_constraints.orientation_constraints.append(cone)
    for q in goals:
        motion.goal_constraints.append(Constraints(joint_constraints=[JointConstraint(joint_name=name,
            position=float(value), tolerance_above=.00085, tolerance_below=.00085, weight=1.)
            for name, value in zip(JOINTS, q, strict=True)]))
    reply = arm.call("/plan_kinematic_path", GetMotionPlan, req, timeout=14.).motion_plan_response
    if reply.error_code.val != 1:
        raise RuntimeError(f"Orientation-constrained native planning error {reply.error_code.val}")
    return reply.trajectory.joint_trajectory


def carry(arm, model, plant, trace):
    from agribot_hil_apple.harvest import world_to_base
    from moveit_msgs.msg import PlanningSceneComponents
    from moveit_msgs.srv import GetPlanningScene, GetStateValidity

    if not arm.parking_engaged or arm.report.get("physical_can") is not False or arm.report.get("harvested"):
        raise RuntimeError("Constrained custody is only for a stationary simulator and an empty tray")
    hold.verify_retained(trace, model)
    body_state = arm.wait_observation()
    attached = arm.call("/get_planning_scene", GetPlanningScene, GetPlanningScene.Request(
        components=PlanningSceneComponents(components=PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS)))
    if not any(a.object.id == model for a in attached.scene.robot_state.attached_collision_objects):
        raise RuntimeError("The actual carried fruit is missing from native collision checking")
    q = np.asarray([arm.joints[name] for name in JOINTS + FINGERS])
    start, initial = plant.pose(q[:6])
    fruit = frontier.physical.same_fruit(body_state, model)
    world = np.asarray(fruit["socket_in_world"]) + Rotation.from_quat(fruit["orientation_in_world"]).apply([0., 0., -.032])
    offset = initial.inv().apply(world_to_base(world, body_state["base_in_world"])-start)
    rates = limits(arm.scenario.parent/"vehicle.urdf")[2][:6]

    def collision(values):
        request = GetStateValidity.Request(robot_state=arm.state([*values, *q[-2:]]), group_name="arm")
        return arm.call("/check_state_validity", GetStateValidity, request, timeout=3.).valid

    candidates = []
    for rotvec, slot in product(ROTATIONS, orbit.SLOTS):
        orientation = Rotation.from_rotvec(rotvec)*initial
        endpoint = np.asarray(slot) - orientation.apply(offset)
        try:
            target = plant.solve(endpoint, orientation, q[:6])
        except (ValueError, RuntimeError):
            continue
        if np.max(abs(target-q[:6])) <= orbit.MAX_JOINT_PATH_RAD and collision(target):
            candidates.append((float(np.linalg.norm(target-q[:6])), target))
    candidates.sort(key=lambda p: p[0])
    failures = []
    for i in range(0, min(len(candidates), 24), 3):
        goals = [entry[1] for entry in candidates[i:i+3]]
        try:
            planned = request_plan(arm, arm.state(q), goals, initial)
            states, points, rotations = sample_native(plant, planned, q[:6])
            checked = loaded.checked_path(plant, states, points, rotations, collision)
            projected = points[-1] + rotations[-1].apply(offset)
            if min(np.linalg.norm(projected-np.asarray(p)) for p in orbit.SLOTS) > .004:
                raise RuntimeError("Native plan would not deliver the center to a cleared tray slot")
        except (ValueError, RuntimeError, TimeoutError) as error:
            failures.append(str(error))
            continue
        fresh = arm.wait_observation()
        now = np.asarray([arm.joints[name] for name in JOINTS + FINGERS])
        if float(fresh["base_speed"]) > .02 or np.max(abs(now[:6]-q[:6])) > .005 or np.max(abs(now[6:]-q[6:])) > .00030:
            raise RuntimeError("The actual loaded start changed during native planning")
        hold.verify_retained(trace, model)
        arm.event("native_constrained_loaded_path", model=model, goal_body_in_base=projected.tolist(),
                  candidates=len(candidates), rejected=failures, **checked)
        arm.execute(loaded.trajectory(states, points, rotations, rates))
        hold.verify_retained(trace, model)
        return
    arm.event("native_constrained_loaded_refused", model=model, goal_count=len(candidates), rejected=failures)
    raise RuntimeError("No certified native orientation-constrained tray path")


def prepare(previous, root, sites):
    source = previous / "protocol.json"
    cfg = read(source)
    if (cfg["schema"] != frontier.SCHEMA or not sites or len(sites) != len(set(sites)) or
            not set(sites) <= {case["site"] for case in cfg["tasks"]}):
        raise ValueError("Specify only original registered refusable loaded trials")
    pins = cfg["inputs"] | fingerprints([source, Path(__file__), Path(loaded.__file__), Path(orbit.__file__)])
    trials = []
    for case in cfg["tasks"]:
        if case["site"] not in sites:
            continue
        path = previous / "results" / (case["key"]+".json")
        status = read(path)
        trace = previous / "trials" / case["key"] / "stem_trace.jsonl"
        log = path.with_suffix(".log")
        if (status["case"] != case or status["verified"] or
                "No branch-continuous MoveIt-checked loaded path" not in log.read_text() or
                not any(r["event"] == "break" and r["left"] and r["right"] for r in hold.trace_rows(trace))):
            raise ValueError("Only actual grasp and stem break with a rejected transfer qualifies")
        pins.update(fingerprints([path, log, trace]))
        trials.append(case)
    require_hashes(pins)
    root.mkdir(parents=True, exist_ok=False)
    save(root/"protocol.json", cfg | dict(inputs=pins, tasks=trials,
        scope="Retry the same original fruit, parked pose and actual gripper; native orientation-constrained loaded transport."))


def worker(root, key):
    with patch.object(frontier, "DOMAIN", DOMAIN), patch.object(orbit, "carry", carry):
        fixed.worker(root, key)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "run", "worker"))
    for field in ("source", "root"):
        p.add_argument("--"+field, type=lambda s: Path(s).resolve(), required=field == "root")
    p.add_argument("--site", action="append", default=[])
    p.add_argument("--key")
    args = p.parse_args()
    if args.command == "prepare":
        if args.source is None:
            p.error("A signed failed fixed-station batch is required")
        prepare(args.source, args.root, args.site)
    elif args.command == "worker":
        worker(args.root, args.key)
    else:
        with patch.object(frontier.batch, "__spec__", __spec__):
            frontier.batch.campaign(args.root)
