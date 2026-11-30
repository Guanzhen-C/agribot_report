"""Preserve route station order while adding genuinely distinct park poses."""

import math

import numpy as np

from .full_orchard_lane_extension import (arrival_positions, extended_stations, geometric_candidates,
                                         select_diverse)


def test_new_yaw_and_lateral_offsets_do_not_move_route_stations():
    centers = [[12., 4., 7., 0.], [21., 9., 1., math.pi/2.]]
    rows, offsets, turns = extended_stations(centers, [0., -.15, .15])
    assert set(rows[:, 0]) == {12., 21.}
    assert (abs(rows[(rows[:, 0] == 12.), 1]-4.) < 1e-10).all()
    assert (abs(rows[(rows[:, 0] == 21.), 2]-1.) < 1e-10).all()
    assert any((offsets == .075) & (turns == 0.))
    assert any((offsets == .15) & (turns == -.13))
    assert not any((offsets == .15) & (turns == 0.))


def test_parking_bias_follows_heading_and_conservative_spheres_both_pass():
    poses = np.array([[10., 2., 2., 0.], [11., 2., 2., math.pi]])
    moved = arrival_positions(poses, -.08)
    np.testing.assert_allclose(moved[:, 1], [1.92, 2.08])
    np.testing.assert_allclose(poses[:, 1], [2., 2.])
    indices, nominal_dist, arrival_dist = geometric_candidates(
        [0, 1, 2], [0., 0., 0.], np.array([[.45, 0., 0.], [.45, 0., 0.], [.45, 0., 0.]]),
        np.array([[.52, 0., 0.], [.78, 0., 0.], [.52, 0., 0.]]), np.array([.05, .05, .55]), .57, .10, .35)
    assert indices.tolist() == [0]
    assert nominal_dist.tolist() == [.45] and arrival_dist.tolist() == [.52]


def test_keep_distinct_park_direction_but_not_an_old_driven_failure():
    poses = np.array([[12., 2., 4., 0.], [13., 2., 4., .13], [14., 2.04, 4., .13]])
    opts, examined = select_diverse(
        np.arange(3), poses, np.zeros(3), poses[:, 3], np.full(3, .43), np.full(3, .43),
        np.full(3, .05), .57, set(), [[2., 4., 0.]], lambda i, p: .05, 3)
    assert examined == 1 and len(opts) == 1
    assert opts[0]["pose"] == [2., 4., .13]
