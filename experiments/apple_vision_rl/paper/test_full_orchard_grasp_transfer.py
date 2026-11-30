import math

import numpy as np

from . import full_orchard_grasp_transfer as transfer
from .park_reach_search import local_xy


def test_transferred_terminal_pose_recreates_measured_fruit_relative_position():
    residual = np.array([-.075, .013, 0., 0., 0., -.045])
    fruit = np.array([3., 7.])
    grasps = np.array([[.4, .35, .64], [.48, -.32, .57]])
    for expected_yaw in (0., 1.45, -math.pi+.01):
        poses = transfer.transfer_requests(fruit, grasps, expected_yaw, residual)
        for grasp, pose in zip(grasps, poses, strict=True):
            xy = pose[:2]+local_xy(residual[:2], pose[2])
            assert math.isclose(math.remainder(pose[2]+residual[5]-expected_yaw, math.tau), 0., abs_tol=1e-9)
            assert np.allclose(local_xy(fruit-xy, -expected_yaw), grasp[:2])


def test_current_and_legacy_approach_events_refer_to_the_executed_fruit():
    pregrasp = dict(event="task_action_executed", action="PREGRASP", model="a")
    current = dict(event="candidate_checked", status="reachable", model="a", azimuth_rad=.4, elevation_rad=.1)
    legacy = dict(event="chain_candidate_verified", labels=[1]*4, model="a", angle=[-.3, -.2])
    assert transfer.verified_direction([current, pregrasp, legacy], "a") == (.4, .1)
    assert transfer.verified_direction([current | {"model": "b"}, legacy, pregrasp], "a") == (-.3, -.2)
    assert transfer.verified_direction([legacy], "a") is None
