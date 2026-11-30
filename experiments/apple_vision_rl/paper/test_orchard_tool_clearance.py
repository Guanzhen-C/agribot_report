from contextlib import ExitStack
import math
import os

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from .full_orchard_axial_sweep import positions
from .full_orchard_tool_parks import shoulder_command
from .orchard_tool_clearance import Probe, approach_frames, express_direction, poses
from .park_reach_search import local_xy


def test_tool_frame_roundtrips_an_anchored_native_approach():
    socket = [1., 2., .65, .18, -.11, .7]
    shoulder = np.array([1.3, 2.1, .50])
    original = (-.72, -.34)
    choice = express_direction(socket, shoulder, .012, original)
    tcp, matrices, rays, stem = approach_frames(socket, [choice])
    reference = tcp[0]-shoulder
    reference -= reference.dot(stem)*stem
    reference /= np.linalg.norm(reference)
    direction = math.cos(original[1])*Rotation.from_rotvec(original[0]*stem).apply(reference) + math.sin(original[1])*stem
    assert np.allclose(rays[0], direction) and np.allclose(matrices[0].T@matrices[0], np.eye(3))
    assert np.linalg.det(matrices[0]) == pytest.approx(1.)


def test_stock_body_command_accounts_for_expected_arrival_residual():
    fruit = np.array([5., 8., .69])
    pivot = np.array([.25, .002, .38])
    bias = np.array([-.083, -.007, 0., 0., 0., -.018])
    bearing, distance, yaw = .37, .39, 2.7
    requested = shoulder_command(fruit, bearing, distance, yaw, pivot, bias)
    settled = np.array(requested[:2])+local_xy(bias[:2], requested[2])
    measured = settled+local_xy(pivot[:2], requested[2]+bias[5])
    assert np.allclose(fruit[:2]-measured, distance*np.array([math.cos(bearing), math.sin(bearing)]))


def test_short_stem_regimes_never_nominate_a_point_outside_its_interior():
    assert .031 not in positions(.04, []) and .031 in positions(.06, [])
    assert positions(.04, [dict(depth_m=.012, checked_endpoint=[(0., -.2)])])[:3] == [.012, .009, .015]


def test_fcl_batch_matches_known_triangle_and_shape_intersections():
    library = os.environ.get("APPLE_RL_TOOL_MESH_LIB")
    if not library:
        pytest.skip("Build the local FCL probe and pass APPLE_RL_TOOL_MESH_LIB")
    with ExitStack() as stack:
        probe = Probe(library, stack)
        triangle = probe.mesh([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]], [[0, 1, 2]])
        ball = probe.sphere(.08)
        transforms = poses(np.array([[0., 0., .03], [0., 0., .20], [2., 0., .02]]), np.repeat(np.eye(3)[None,:,:], 3, axis=0))
        assert probe.hits(triangle, ball, transforms).tolist() == [True, False, False]
        shift = poses(np.array([[2., 0., 0.]]), np.eye(3)[None,:,:])
        assert probe.hits(triangle, ball, transforms, shift).tolist() == [False, False, True]
