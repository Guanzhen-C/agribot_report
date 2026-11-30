"""Check the real ROS requests and reversible planning-only payload changes."""

from types import SimpleNamespace
import math

from moveit_msgs.msg import AttachedCollisionObject, CollisionObject, RobotState
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from .chain_oracle import NoPlan, state
from .orchard_loaded_grasp_ros_requests import make_request
from .orchard_loaded_grasp_selection import SLOTS, planning_payload
from .orchard_min_turn_carry_probe import MAX_TILT_FROM_CLOSE_RAD
from .orchard_seeded_station_probe import seeded_ik


def test_drop_slots_clear_all_stock_walls():
    assert len(SLOTS) == len(set(SLOTS))
    radius = .035
    for x, y, z in SLOTS:
        assert -.15+radius < x < .03-radius
        assert abs(y) < .14-radius
        assert z > .28+radius


def test_native_motion_request_keeps_the_original_orientation_and_bound():
    want = Rotation.from_euler("xyz", [.14, .23, -.12])
    request = make_request(RobotState(is_diff=True), [np.zeros(6)], want).motion_plan_request
    cone, = request.path_constraints.orientation_constraints
    actual = cone.orientation
    np.testing.assert_allclose([actual.x, actual.y, actual.z, actual.w], want.as_quat())
    assert math.sqrt(sum(v*v for v in (cone.absolute_x_axis_tolerance,
        cone.absolute_y_axis_tolerance, cone.absolute_z_axis_tolerance))) < MAX_TILT_FROM_CLOSE_RAD
    assert cone.link_name == "manipulator_tcp" and cone.header.frame_id == "base_link"
    assert len(request.goal_constraints[0].joint_constraints) == 6


def test_denied_hypothetical_path_restores_the_original_fruit():
    target = CollisionObject(id="original", operation=CollisionObject.ADD)
    attachment = AttachedCollisionObject(link_name="manipulator_gripper_shell", object=target)
    events = []
    oracle = SimpleNamespace(target=target, attachment=lambda _: attachment,
        apply=lambda **event: events.append(event), has_world_object=lambda name: name == "original")
    with pytest.raises(RuntimeError, match="rehearsal refusal"):
        with planning_payload(oracle, None):
            raise RuntimeError("rehearsal refusal")
    assert events[0]["attachments"] == [attachment]
    assert events[1]["attachments"][0].object.operation == CollisionObject.REMOVE
    assert events[2]["world"] == [target]


def test_numeric_seed_cannot_bypass_native_collision_or_fk():
    expected = np.array([.25, .10, .31])
    arm = SimpleNamespace(lower=np.full(6, -4.), upper=np.full(6, 4.),
                         solve=lambda xyz, attitude, hint: np.zeros(6))
    oracle = SimpleNamespace(valid=lambda _: SimpleNamespace(valid=False), fk=lambda _: (expected, Rotation.identity()))
    initial = state([0.]*8)
    target = Rotation.identity().as_quat()
    with pytest.raises(NoPlan, match="collision"):
        seeded_ik(oracle, arm, expected, target, initial)
    oracle.valid = lambda _: SimpleNamespace(valid=True)
    oracle.fk = lambda _: (expected+.01, Rotation.identity())
    with pytest.raises(NoPlan, match="native FK"):
        seeded_ik(oracle, arm, expected, target, initial)
    oracle.fk = lambda _: (expected, Rotation.identity())
    assert len(seeded_ik(oracle, arm, expected, target, initial).joint_state.position) == 8
