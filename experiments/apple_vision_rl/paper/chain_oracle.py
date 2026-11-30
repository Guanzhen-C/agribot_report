"""Bounded MoveIt supervision for approach, payload escape and tray transfer.

This node has no actuator publisher. It modifies only its private planning
scene and never attaches, detaches, or moves a Gazebo entity.
"""

import copy
import math
import time
from collections import Counter

from geometry_msgs.msg import Point
from moveit_msgs.msg import (AllowedCollisionEntry, AttachedCollisionObject, CollisionObject,
                            Constraints, JointConstraint, PlanningScene, PlanningSceneComponents, RobotState)
from moveit_msgs.srv import (ApplyPlanningScene, GetCartesianPath, GetMotionPlan, GetPlanningScene,
                            GetPositionFK, GetPositionIK, GetStateValidity)
import numpy as np
import rclpy
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from shape_msgs.msg import Mesh, MeshTriangle, SolidPrimitive

from agribot_hil_apple.arm_preflight import FINGERS, JOINTS, STOW, approach_orientation
from agribot_hil_apple.fruit_geometry import stem_dimensions
from agribot_hil_apple.harvest import pose
from parked_scene import CAMERA, wrist_orientation_in_shell
from .chain_learning import STAGES
from .chain_sweep import PREGRASP_DISTANCE, RETREATS


GRIPPER = "manipulator_gripper_shell"
PADS = ("manipulator_finger1", "manipulator_finger2")
FINGERTIP_HOLD = .0013
TRAY_DROP_CENTER = np.array([-.06, -.08, .38])
SCREEN_IK_SEC = .08


class NoPlan(RuntimeError):
    """A negative under the current solver budget, not a proof of impossibility."""


def pose_parts(message):
    p, q = message.position, message.orientation
    return np.array([p.x, p.y, p.z]), Rotation.from_quat([q.x, q.y, q.z, q.w])


def state(positions=STOW):
    result = RobotState(is_diff=True)
    result.joint_state.name = JOINTS+FINGERS
    result.joint_state.position = list(positions)
    return result


def finish_state(trajectory, start):
    positions = dict(zip(start.joint_state.name, start.joint_state.position, strict=True))
    positions.update(zip(trajectory.joint_names, trajectory.points[-1].positions, strict=True))
    return state([positions[name] for name in JOINTS+FINGERS])


def frame_at_grasp(target, shoulder, stem, azimuth, elevation):
    horizontal = target-shoulder
    horizontal -= np.dot(horizontal, stem)*stem
    if np.linalg.norm(horizontal) < 1e-6:
        raise NoPlan("stem/shoulder do not define an approach plane")
    horizontal /= np.linalg.norm(horizontal)
    cross = Rotation.from_rotvec(stem*azimuth).apply(horizontal)
    direction = math.cos(elevation)*cross+math.sin(elevation)*stem
    return direction, approach_orientation(target, target-direction, stem)


def mark_remove(name):
    return CollisionObject(id=name, operation=CollisionObject.REMOVE)


def fruit_object(name, socket, rotation, stem_m):
    shape = stem_dimensions(stem_m)
    fruit = CollisionObject(id=name, operation=CollisionObject.ADD,
        primitives=[SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[.035]),
                    SolidPrimitive(type=SolidPrimitive.CYLINDER, dimensions=[shape["collision_length"], .0018])],
        primitive_poses=[pose(socket+rotation.apply([0, 0, height]), rotation.as_quat())
                         for height in (-.032, shape["collision_center"])])
    fruit.header.frame_id = "base_link"
    return fruit


class ChainChecks:
    def __init__(self, request_service, ik_sec=.18, plan_sec=.55):
        self.request_service, self.calls = request_service, Counter()
        self.ik_sec, self.plan_sec = ik_sec, plan_sec
        self.known = set()
        self.acm = None
        self.target = None
        self.start = state()
        self.last_staging = None

    def call(self, name, service, request):
        self.calls[name] += 1
        return self.request_service(name, service, request)

    def apply(self, world=(), attachments=(), acm=None):
        scene = PlanningScene(is_diff=True)
        scene.robot_state.is_diff = True
        scene.robot_state.attached_collision_objects = list(attachments)
        scene.world.collision_objects = list(world)
        if acm is not None:
            scene.allowed_collision_matrix = acm
        if not self.call("/apply_planning_scene", ApplyPlanningScene, ApplyPlanningScene.Request(scene=scene)).success:
            raise RuntimeError("MoveIt rejected the research planning scene")

    def fk(self, start, link="manipulator_tcp"):
        request = GetPositionFK.Request(robot_state=start, fk_link_names=[link])
        request.header.frame_id = "base_link"
        result = self.call("/compute_fk", GetPositionFK, request)
        if result.error_code.val != 1 or not result.pose_stamped:
            raise RuntimeError(f"FK failed for {link}: {result.error_code.val}")
        return pose_parts(result.pose_stamped[0].pose)

    def configure(self, base, vertices, triangles, items, target_site):
        inverse = Rotation.from_quat(base[3:]).inv()
        xyz = inverse.apply(np.asarray(vertices)-base[:3])
        world = [CollisionObject(id="orchard_branches", operation=CollisionObject.ADD,
                                 meshes=[Mesh(vertices=[Point(x=float(x), y=float(y), z=float(z)) for x, y, z in xyz],
                                              triangles=[MeshTriangle(vertex_indices=t) for t in triangles])],
                                 mesh_poses=[pose([0, 0, 0])])]
        for item in items:
            socket = inverse.apply(np.asarray(item["socket_pose"][:3])-base[:3])
            rot = inverse*Rotation.from_euler("xyz", item["socket_pose"][3:])
            fruit = fruit_object(item["site"], socket, rot, item["stem_m"])
            if item["site"] == target_site:
                self.target = fruit
                self.grasp = socket+rot.apply([0, 0, .02])
                self.stem = rot.apply([0, 0, 1.])
            world.append(fruit)
        current = {obj.id for obj in world}
        if target_site is not None and target_site not in current:
            raise ValueError("Planning target not present")
        if self.acm is None:
            req = GetPlanningScene.Request(components=PlanningSceneComponents(
                components=PlanningSceneComponents.ALLOWED_COLLISION_MATRIX))
            self.acm = self.call("/get_planning_scene", GetPlanningScene, req).scene.allowed_collision_matrix
        matrix = copy.deepcopy(self.acm)
        if target_site is not None:
            old = len(matrix.entry_names)
            names = list(matrix.entry_names)+[target_site] if target_site not in matrix.entry_names else list(matrix.entry_names)
            rows = [list(entry.enabled)+[False]*(len(names)-old) for entry in matrix.entry_values]
            rows.extend([[False]*len(names) for _ in range(len(names)-old)])
            for finger in PADS:
                if finger not in names:
                    raise RuntimeError(f"Expected a gripper touch link in MoveIt: {finger}")
                i, j = names.index(finger), names.index(target_site)
                rows[i][j] = rows[j][i] = True
            matrix.entry_names = names
            matrix.entry_values = [AllowedCollisionEntry(enabled=row) for row in rows]
        for obj in world:
            obj.header.frame_id = "base_link"
        self.apply(world+[mark_remove(name) for name in sorted(self.known-current)], acm=matrix)
        self.known = current
        self.inspect_start(self.start)

    def inspect_start(self, initial):
        self.start = initial
        valid = self.valid(self.start)
        self.start_contacts = [] if valid.valid else [(c.contact_body_1, c.contact_body_2) for c in valid.contacts]
        self.start_valid = valid.valid
        self.shoulder, _ = self.fk(self.start, "manipulator_link1")

    def valid(self, start):
        return self.call("/check_state_validity", GetStateValidity,
                         GetStateValidity.Request(robot_state=start, group_name="arm"))

    def ik(self, xyz, quat, start):
        request = GetPositionIK.Request()
        ik = request.ik_request
        ik.group_name, ik.ik_link_name, ik.robot_state = "arm", "manipulator_tcp", start
        ik.pose_stamped.header.frame_id = "base_link"
        ik.pose_stamped.pose = pose(xyz, quat)
        ik.timeout.nanosec, ik.avoid_collisions = round(1e9*self.ik_sec), True
        result = self.call("/compute_ik", GetPositionIK, request)
        if result.error_code.val != 1:
            raise NoPlan(f"IK code {result.error_code.val}")
        values = dict(zip(result.solution.joint_state.name, result.solution.joint_state.position, strict=True))
        return state([values[n] for n in JOINTS]+list(start.joint_state.position[-2:]))

    def screen_approaches(self, angles):
        """Cheap order hints; a miss is not a collision proof or a feasibility veto."""
        if not self.start_valid:
            return []
        previous = self.ik_sec
        results = []
        self.ik_sec = SCREEN_IK_SEC
        try:
            for az, el in angles:
                try:
                    direction, quat = frame_at_grasp(self.grasp, self.shoulder, self.stem, az, el)
                    self.ik(self.grasp-PREGRASP_DISTANCE*direction, quat, self.start)
                    error = None
                except NoPlan as exc:
                    error = str(exc)
                results.append(dict(angle=[az, el], error=error))
        finally:
            self.ik_sec = previous
        return results

    def cartesian(self, start, goal, quat):
        request = GetCartesianPath.Request(start_state=start, group_name="arm", link_name="manipulator_tcp",
                                           waypoints=[pose(goal, quat)], max_step=.003, avoid_collisions=True)
        request.header.frame_id = "base_link"
        result = self.call("/compute_cartesian_path", GetCartesianPath, request)
        trajectory = result.solution.joint_trajectory
        joints = np.asarray([p.positions for p in trajectory.points])
        if result.error_code.val != 1 or result.fraction < .999 or len(joints) < 2:
            raise NoPlan(f"Cartesian fraction {result.fraction:.3f}")
        change = np.abs(np.diff(joints, axis=0))
        if change.max() > .2 or change.sum(axis=0).max() > np.pi:
            raise NoPlan("Cartesian joint discontinuity")
        return finish_state(trajectory, start)

    def trajectory(self, start, goal):
        request = GetMotionPlan.Request()
        query = request.motion_plan_request
        query.group_name, query.pipeline_id, query.planner_id = "arm", "ompl", "RRTConnectkConfigDefault"
        query.start_state = start
        query.num_planning_attempts, query.allowed_planning_time = 1, self.plan_sec
        query.max_velocity_scaling_factor = query.max_acceleration_scaling_factor = .8
        query.goal_constraints = [Constraints(joint_constraints=[JointConstraint(joint_name=n,
            position=value, tolerance_above=.002, tolerance_below=.002, weight=1.)
            for n, value in zip(JOINTS, goal.joint_state.position[:len(JOINTS)], strict=True)])]
        result = self.call("/plan_kinematic_path", GetMotionPlan, request).motion_plan_response
        trajectory = result.trajectory.joint_trajectory
        if result.error_code.val != 1 or not trajectory.points:
            raise NoPlan(f"motion planning code {result.error_code.val}")
        return trajectory

    def plan(self, start, goal):
        return finish_state(self.trajectory(start, goal), start)

    def attachment(self, closed):
        origin, rotation = self.fk(closed, GRIPPER)
        carried = copy.deepcopy(self.target)
        carried.header.frame_id = GRIPPER
        carried.primitive_poses = [pose(rotation.inv().apply(xyz-origin), (rotation.inv()*quat).as_quat())
                                   for xyz, quat in map(pose_parts, self.target.primitive_poses)]
        return AttachedCollisionObject(link_name=GRIPPER, object=carried,
                                       touch_links=[*PADS, GRIPPER, "manipulator_link6"])

    def has_world_object(self, name):
        req = GetPlanningScene.Request(components=PlanningSceneComponents(
            components=PlanningSceneComponents.WORLD_OBJECT_NAMES))
        world = self.call("/get_planning_scene", GetPlanningScene, req).scene.world
        return any(item.id == name for item in world.collision_objects)

    def check(self, azimuth, elevation):
        self.last_staging = None
        start, calls = time.monotonic(), sum(self.calls.values())
        labels, details = [None]*len(STAGES), {}
        if not self.start_valid:
            labels[0] = 0
            details["approach"] = f"stowed state collision: {self.start_contacts}"
        else:
            try:
                self._check(azimuth, elevation, labels, details)
            except NoPlan as error:
                missing = labels.index(None)
                labels[missing] = 0
                details[STAGES[missing]] = str(error)
        return dict(labels=labels, details=details, planning_calls=sum(self.calls.values())-calls,
                    wall_sec=time.monotonic()-start)

    def _check(self, azimuth, elevation, labels, details):
        direction, quat = frame_at_grasp(self.grasp, self.shoulder, self.stem, azimuth, elevation)
        staging = self.grasp-PREGRASP_DISTANCE*direction
        try:
            pre = self.ik(staging, quat, self.start)
            grasp_state = self.cartesian(pre, self.grasp, quat)
        except NoPlan:
            goal = self.ik(self.grasp, quat, self.start)
            pre = self.ik(staging, quat, goal)
            grasp_state = self.cartesian(pre, self.grasp, quat)
        trajectory = self.trajectory(self.start, pre)
        planned_pre = finish_state(trajectory, self.start)
        self.last_staging = (trajectory, staging, direction, quat)
        labels[0] = 1
        shell, shell_rotation = self.fk(planned_pre, GRIPPER)
        details["staging_camera_in_base"] = [*(shell+shell_rotation.apply(CAMERA)).tolist(),
                                               *(shell_rotation*wrist_orientation_in_shell()).as_quat().tolist()]
        self._loaded(grasp_state, direction, quat, labels, details)

    def check_current_grasp(self, measured):
        """Repeat the loaded check immediately before hardware-independent closure."""
        start, calls = time.monotonic(), sum(self.calls.values())
        labels, details = [1, None, None, None], {}
        _, rotation = self.fk(measured)
        try:
            self._loaded(measured, rotation.apply([0., 0., 1.]), rotation.as_quat(), labels, details)
        except NoPlan as error:
            missing = labels.index(None)
            labels[missing] = 0
            details[STAGES[missing]] = str(error)
        return dict(labels=labels, details=details, planning_calls=sum(self.calls.values())-calls,
                    wall_sec=time.monotonic()-start)

    def _loaded(self, grasp_state, direction, quat, labels, details):
        closed = state([*grasp_state.joint_state.position[:-2], FINGERTIP_HOLD, FINGERTIP_HOLD])
        attached = self.attachment(closed)
        removal = AttachedCollisionObject(link_name=GRIPPER, object=mark_remove(self.target.id))
        self.apply(attachments=[attached])
        loaded, placed = True, False
        try:
            if not self.valid(closed).valid:
                raise NoPlan("collision at the presumed held state")
            xyz, rot = self.fk(closed)
            apple, _ = pose_parts(self.target.primitive_poses[0])
            apple_in_tcp = rot.inv().apply(apple-xyz)
            down = Rotation.from_euler("x", np.pi)
            tray = TRAY_DROP_CENTER-down.apply(apple_in_tcp)
            horizon = direction-np.dot(direction, self.stem)*self.stem
            if np.linalg.norm(horizon) < 1e-6:
                raise NoPlan("retreat has no tangent component")
            horizon /= np.linalg.norm(horizon)
            details["retreat_attempts"] = []
            for reach, drop in RETREATS:
                try:
                    clear = self.cartesian(closed, xyz-reach*horizon-drop*self.stem, quat)
                except NoPlan as error:
                    details["retreat_attempts"].append(str(error))
                    continue
                labels[1] = 1
                try:
                    overhead = self.ik(tray, down.as_quat(), clear)
                    overhead = self.plan(clear, overhead)
                except NoPlan as error:
                    details["retreat_attempts"].append(str(error))
                    continue
                labels[2] = 1
                details["selected_retreat_m"] = [reach, drop]
                break
            else:
                raise NoPlan("no validated loaded retreat/transfer in this direction")
            deposited = CollisionObject(id="research_deposited", operation=CollisionObject.ADD,
                primitives=[SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[.035])],
                primitive_poses=[pose([-.06, -.08, .245])])
            deposited.header.frame_id = "base_link"
            # Removing an attached object can also restore it to the world. Remove that stale copy.
            self.apply(attachments=[removal])
            loaded = False
            remove = [mark_remove(self.target.id)] if self.has_world_object(self.target.id) else []
            self.apply(world=[deposited, *remove])
            placed = True
            opened = state([*overhead.joint_state.position[:-2], *STOW[-2:]])
            self.plan(opened, state())
            labels[3] = 1
        finally:
            if loaded:
                self.apply(attachments=[removal])
            remove = [mark_remove("research_deposited")] if placed else []
            self.apply(world=[*remove, self.target])


class ChainOracle(ChainChecks, Node):
    def __init__(self, ik_sec=.18, plan_sec=.55, joint_names=()):
        Node.__init__(self, "orchard_chain_labeler")
        ChainChecks.__init__(self, self.service, ik_sec, plan_sec)
        self.service_clients = {}
        # MoveGroup needs a current state even when a query supplies its start state.
        self.sim_state = self.create_publisher(JointState, "/joint_states", 1)
        joints = dict(zip(JOINTS+FINGERS, STOW, strict=True))
        self.feedback = JointState(name=list(joints)+[name for name in joint_names if name not in joints])
        self.feedback.position = [joints.get(name, 0.) for name in self.feedback.name]
        self.create_timer(.04, self.publish_state)

    def publish_state(self):
        self.feedback.header.stamp = self.get_clock().now().to_msg()
        self.sim_state.publish(self.feedback)

    def service(self, name, service, request):
        if name not in self.service_clients:
            self.service_clients[name] = self.create_client(service, name)
            if not self.service_clients[name].wait_for_service(timeout_sec=30.):
                raise TimeoutError(f"Service unavailable: {name}")
        future = self.service_clients[name].call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=6.)
        if not future.done() or future.result() is None:
            raise TimeoutError(f"Service transport timeout: {name}")
        return future.result()
