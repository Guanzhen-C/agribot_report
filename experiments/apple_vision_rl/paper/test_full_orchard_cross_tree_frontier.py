import math

import numpy as np
from scipy.spatial.transform import Rotation

from .full_orchard_cross_tree_frontier import DirectedRoute, radial, transport


def test_radial_frame_comes_from_the_original_tree_association():
    trees = [{"tree_center": [10., 20.]}, {"tree_center": [10., 21.]}]
    socket = [10., 20.4, .8, 0., 0., 2.]
    forward = radial({"tree": 0, "socket_pose": socket}, trees)
    reverse = radial({"tree": 1, "socket_pose": socket}, trees)
    assert math.isclose(forward[0], math.pi/2) and math.isclose(forward[1], .4)
    assert math.isclose(reverse[0], -math.pi/2) and math.isclose(reverse[1], .6)
    assert radial({"tree": 0, "socket_pose": [10.,20.01,.8]}, trees) is None


def test_rigid_body_transport_keeps_target_and_approach_in_the_same_arm_coordinates():
    socket, target = np.array([1.,2.,.74]), np.array([8.,11.,.93])
    body = np.r_[[.9,2.3,.07], Rotation.from_euler("xyz", [.03,.06,.012]).as_quat()]
    moved, after_ray = transport(body, socket, target, 1.2, [0.,1.,0.])
    old, new = Rotation.from_quat(body[3:]), Rotation.from_quat(moved[3:])
    np.testing.assert_allclose(old.inv().apply(socket-body[:3]), new.inv().apply(target-moved[:3]))
    np.testing.assert_allclose(old.inv().apply([0.,1.,0.]), new.inv().apply(after_ray))


def test_route_projection_uses_the_same_travel_direction_and_keeps_original_waypoints_clear():
    route = DirectedRoute([[1.,.1,0.,0.], [4.,1.,.3,0.], [8.,1.,0.,math.pi],
                           [12.,0.,0.,0.], [15.,2.,0.,-3.12]], [12.,22.])
    assert route.project([1.,0.,0.]) == (4.,.3)
    assert route.project([1.,0.,math.pi]) == (8.,0.)
    assert route.project([1.,0.,math.pi/2]) is None
    assert route.project([10.,0.,0.]) is None
