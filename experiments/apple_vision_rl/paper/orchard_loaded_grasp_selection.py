"""Screen the actual stock orchard grasp for retained-fruit tray transport before closing."""

import argparse
from contextlib import contextmanager
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from ..parked_scene import FINGERS, JOINTS
from . import continuous_loaded_carry as loaded, orchard_constrained_custody as custody
from . import orchard_fixed_station_retry as fixed, orchard_new_station_collection as frontier
from . import orchard_min_turn_carry_probe as hold, orchard_orbit_carry_probe as orbit
from . import orchard_stem_twist_teacher as stem
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


DOMAIN = "97"
ROTATIONS = ((0., 0., 0.), (0., 0., .17), (0., 0., -.17), (.17, 0., 0.), (-.17, 0., 0.))
# Stock inner tray: x [-.15,.03], y [-.14,.14], top .28. Radius .035 plus clearance.
SLOTS = tuple(dict.fromkeys((*orbit.SLOTS, *product((-.094, -.060, -.026),
    (-.087, -.042, 0., .042, .087), (.355, .385)))))


@contextmanager
def planning_payload(oracle, grasp):
    from moveit_msgs.msg import AttachedCollisionObject
    from .chain_oracle import GRIPPER, mark_remove

    target = oracle.target
    attached = oracle.attachment(grasp)
    try:
        oracle.apply(attachments=[attached])
        yield
    finally:
        oracle.apply(attachments=[AttachedCollisionObject(link_name=GRIPPER, object=mark_remove(target.id))])
        oracle.apply(world=[target])
        if not oracle.has_world_object(target.id):
            raise RuntimeError("Planning-only rehearsal did not restore the original anchored fruit")


def seek_goal(arm, oracle, plant, q, rotation, offset):
    from .chain_oracle import state

    goals, failures = [], []
    for delta, slot in product(ROTATIONS, SLOTS):
        orient = Rotation.from_rotvec(delta)*rotation
        endpoint = np.asarray(slot)-orient.apply(offset)
        try:
            target = plant.solve(endpoint, orient, q[:6])
        except (RuntimeError, ValueError):
            continue
        if np.max(abs(target-q[:6])) <= orbit.MAX_JOINT_PATH_RAD and oracle.valid(state([*target,*q[6:]])).valid:
            goals.append((float(np.linalg.norm(target-q[:6])), target))
        if len(goals) >= 6:
            break
    if not goals:
        raise RuntimeError("No collision-free inner-tray goal with the rehearsed grasp attitude")
    goals.sort(key=lambda row:row[0])
    for i in range(0, len(goals), 3):
        try:
            path = custody.request_plan(arm, state(q), [r[1] for r in goals[i:i+3]], rotation)
            qs, xyzs, rs = custody.sample_native(plant, path, q[:6])
            audit = loaded.checked_path(plant, qs, xyzs, rs,
                lambda joint: oracle.valid(state([*joint,*q[6:]])).valid)
            center = xyzs[-1]+rs[-1].apply(offset)
            if min(np.linalg.norm(center-np.asarray(p)) for p in SLOTS) > .004:
                raise RuntimeError("Rehearsed endpoint does not put the fruit inside a stock drop slot")
            return audit | dict(goal_count=len(goals), center_in_base=center.tolist())
        except (RuntimeError, ValueError, TimeoutError) as e:
            failures.append(str(e))
    raise RuntimeError("No rehearsed loaded route: " + "; ".join(failures))


def select(arm, model, seed_angle, depth):
    from moveit_msgs.msg import PlanningSceneComponents
    from moveit_msgs.srv import GetPlanningScene
    from agribot_hil_apple.harvest import world_to_base
    from .chain_oracle import ChainChecks, FINGERTIP_HOLD, frame_at_grasp, pose_parts, state
    from .park_reach_search import SEARCH_ANGLES

    def request(name, kind, request, timeout=8.):
        return arm.call(name, kind, request, timeout=timeout)

    seen = arm.wait_observation()
    arm.environment(seen)
    if not arm.parking_engaged or arm.report.get("physical_can") is not False:
        raise RuntimeError("Rehearsal must not run outside the fixed private simulator")
    oracle = ChainChecks(request, ik_sec=.35, plan_sec=3.)
    req = GetPlanningScene.Request(components=PlanningSceneComponents(
        components=PlanningSceneComponents.WORLD_OBJECT_GEOMETRY | PlanningSceneComponents.ROBOT_STATE_ATTACHED_OBJECTS))
    scene = arm.call("/get_planning_scene", GetPlanningScene, req).scene
    if scene.robot_state.attached_collision_objects:
        raise RuntimeError("Planning-only rehearsal requires the fruit to be still on its tree")
    oracle.target, = (f for f in scene.world.collision_objects if f.id == model)
    initial = arm.state()
    oracle.inspect_start(initial)
    if not oracle.start_valid:
        raise RuntimeError("The original stowed start is not collision-free")
    original = frontier.physical.same_fruit(seen, model)
    axis = np.asarray(original["stem_axis_in_base"])
    grasp = world_to_base(np.asarray(original["socket_in_world"]), seen["base_in_world"])+depth*axis
    center, _ = pose_parts(oracle.target.primitive_poses[0])
    plant = arm.twist_plant
    angles = tuple(dict.fromkeys((*SEARCH_ANGLES, tuple(seed_angle))))
    options = []
    for angle in angles:
        # Approach with a different azimuth is a genuinely different grasp, not a retry of the losing pose.
        try:
            direction, quat = frame_at_grasp(grasp, oracle.shoulder, axis, *angle)
            before = grasp-.075*direction
            try:
                staged = oracle.ik(before, quat, initial)
                almost = oracle.cartesian(staged, grasp, quat)
            except RuntimeError:
                close = oracle.ik(grasp, quat, initial)
                staged = oracle.ik(before, quat, close)
                almost = oracle.cartesian(staged, grasp, quat)
            g = np.asarray(almost.joint_state.position[:6])
            closed = state([*g,FINGERTIP_HOLD,FINGERTIP_HOLD])
            xyz, attitude = plant.pose(g)
            offset = attitude.inv().apply(center-xyz)
            tangent = direction-(direction@axis)*axis
            tangent /= np.linalg.norm(tangent)
        except (ValueError, RuntimeError, TimeoutError) as error:
            options.append(dict(angle=angle, stage="approach", rejected=str(error)))
            continue
        for sign in (1., -1.):
            try:
                twisted = Rotation.from_quat(stem.twist_rotation(attitude.as_quat(), axis, sign*stem.ANGLE_RAD))
                after = oracle.cartesian(closed, xyz, twisted.as_quat())
                with planning_payload(oracle, closed):
                    removed = oracle.cartesian(after, xyz-.05*tangent-.03*axis, twisted.as_quat())
                    q = np.asarray(removed.joint_state.position)
                    _, qrot = plant.pose(q[:6])
                    review = seek_goal(arm, oracle, plant, q, qrot, offset)
                oracle.trajectory(initial, staged)
            except (ValueError, RuntimeError, TimeoutError) as error:
                options.append(dict(angle=angle, twist_sign=sign, stage="loaded", rejected=str(error)))
                continue
            arm.event("grasp_rehearsed_with_loaded_path", model=model, angle=list(angle), twist_sign=sign,
                      rejected=options, **review)
            return angle, sign
    arm.event("grasp_rehearsal_refused", model=model, rejected=options)
    raise RuntimeError("No physically checkable grasp angle reaches the original tray without an uncontrolled wrist turn")


class RehearsedTwist(frontier.adaptive.Twist):
    def cartesian(self, start, target):
        if self.axis is None:
            return self.original_cartesian(start, target)
        from agribot_hil_apple.harvest import pose

        axis, self.axis = self.axis, None
        sign = self.arm.rehearsed_twist_sign
        actual = self.arm.fk()
        xyz = np.array([actual.position.x, actual.position.y, actual.position.z])
        quaternion = [actual.orientation.x, actual.orientation.y, actual.orientation.z, actual.orientation.w]
        rotated = stem.twist_rotation(quaternion, axis, sign*stem.ANGLE_RAD)
        path = self.original_cartesian(start, pose(xyz, rotated))
        points = [self.plant.pose(knot.positions) for knot in path.points]
        if len(points) < 2:
            raise RuntimeError("The live twist has no measured branch candidate")
        drift = max(float(np.linalg.norm(p-xyz)) for p, _ in points)
        angular = float((points[-1][1].inv()*Rotation.from_quat(rotated)).magnitude())
        if drift > stem.MAX_TIP_DRIFT_M or angular > stem.MAX_ORIENTATION_ERROR_RAD:
            raise RuntimeError("The native live twist would leave the original grip envelope")
        self.arm.event("expert_stem_twist_checked", angle_rad=sign*stem.ANGLE_RAD, tip_drift_m=drift,
                       endpoint_error_rad=angular, source="rehearsed-and-checked-again")
        return path


def worker(root, key):
    pick = frontier.physical.run_pick

    def acquire(arm, model, trace, angles, depth, mode):
        directions, side = select(arm, model, angles, depth)
        arm.rehearsed_twist_sign = side
        return pick(arm, model, trace, directions, depth, mode)

    with (patch.object(frontier, "DOMAIN", DOMAIN), patch.object(orbit, "carry", custody.carry),
          patch.object(orbit, "SLOTS", SLOTS), patch.object(custody, "ROTATIONS", ROTATIONS),
          patch.object(frontier.adaptive, "Twist", RehearsedTwist),
          patch.object(frontier.physical, "run_pick", acquire)):
        fixed.worker(root, key)


def prepare(source, out, names):
    path = source/"protocol.json"
    cfg = read(path)
    tasks = [r for r in cfg["tasks"] if r["site"] in names]
    if not tasks or set(names) != {r["site"] for r in tasks}:
        raise ValueError("Choose an original signed failed station")
    evidence = [source/"results"/(r["key"]+".json") for r in tasks]
    if any(read(f)["verified"] for f in evidence):
        raise ValueError("Do not repeat an already verified trial as a new orchard sample")
    pins = cfg["inputs"] | fingerprints([path, *evidence, Path(__file__), Path(custody.__file__),
                                         Path(__file__).with_name("chain_oracle.py")])
    require_hashes(pins)
    out.mkdir(parents=True, exist_ok=False)
    save(out/"protocol.json", cfg | dict(tasks=tasks, inputs=pins, scope="Original fruit and park; choose a grasp only after "
        "an independent native loaded path rehearsal, then require actual break and physical stow-to-tray."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "run", "worker"))
    p.add_argument("--root", type=lambda raw: Path(raw).resolve(), required=True)
    p.add_argument("--source", type=lambda raw: Path(raw).resolve())
    p.add_argument("--site", action="append", default=[])
    p.add_argument("--key")
    a = p.parse_args()
    if a.command == "prepare":
        if a.source is None:
            p.error("A frozen original attempt is required")
        prepare(a.source, a.root, a.site)
    elif a.command == "worker":
        worker(a.root, a.key)
    else:
        with patch.object(frontier.batch, "__spec__", __spec__):
            frontier.batch.campaign(a.root)
