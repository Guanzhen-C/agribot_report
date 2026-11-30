import math

import pytest

from .full_orchard_corner_kinematics import inspect, segments


class Clear:
    config = {"resolution": .1}

    def covers_footprint(self, pose, footprint):
        return .05 < abs(pose[1]) or pose[0] < 4.


def test_direction_uses_body_yaw_and_detects_switches():
    path = [(0., 0., math.pi), (-1., 0., math.pi), (-.6, 0., -math.pi)]
    directions = segments(path)
    assert directions["forward_m"] == pytest.approx(1.)
    assert directions["reverse_m"] == pytest.approx(.4)
    assert directions["switches"] == 1


def test_native_success_does_not_override_old_endpoint_or_footprint_checks():
    first, end = (0., 0., 0.), (2., 0., 0.)
    proof = inspect(Clear(), [], first, end, ([first, end], "succeeded", .01), allow_reverse=False)
    assert proof["accepted"]
    distant = (3., 0., 0.)
    assert not inspect(Clear(), [], first, distant, ([first, end], "succeeded", .01), allow_reverse=False)["accepted"]
    crossing = (5., 0., 0.)
    assert not inspect(Clear(), [], first, crossing, ([first, crossing], "succeeded", .01), allow_reverse=True)["accepted"]


def test_reverse_cannot_be_admitted_as_forward_native_path():
    ahead, behind = (0., 0., 0.), (-1., 0., 0.)
    ret = ([ahead, behind], "succeeded", .01)
    assert not inspect(Clear(), [], ahead, behind, ret, allow_reverse=False)["accepted"]
    assert inspect(Clear(), [], ahead, behind, ret, allow_reverse=True)["accepted"]


def test_multi_goal_link_still_contains_intermediate_required_waypoint():
    first, end = (0., 0., 0.), (2., 0., 0.)
    proof = inspect(Clear(), [], first, end, ([first, end], "succeeded", .01), allow_reverse=False,
                    via=[(1., 2., 0.)])
    assert not proof["accepted"]
    assert proof["reason"] == "ordered_required_waypoint_missing"
