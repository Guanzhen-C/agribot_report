import math
from types import SimpleNamespace

import pytest

from experiments.apple_vision_rl.paper.joint_routes import arc
from experiments.apple_vision_rl.paper.route_arc_control import ForwardArc
from mobile_trial import shorter_exit


@pytest.mark.parametrize("direction, sign", [("forward", 1), ("reverse", -1)])
def test_shortened_exit_agrees_with_the_tracking_reference(direction, sign):
    start = [2., 3., -.7]
    curvature = .32
    path = [arc(start, sign * curvature, sign * i / 20) for i in range(24)]
    route = dict(direction=direction, path=path, curvature_m_inv=curvature, arc_length_m=1.15)
    clear = SimpleNamespace(covers_footprint=lambda _pose, _hull: True)
    shorter = shorter_exit(route, 1.0, clear, [(-.3, -.3), (.3, .3)])

    assert shorter["direction"] == direction
    reference = ForwardArc((start[0], start[1], start[2] + (math.pi if sign == -1 else 0.)),
                           1.0, curvature, 1.3)
    for pose in shorter["path"]:
        _, lateral, heading = reference.project(pose[:2], pose[2] + (math.pi if sign == -1 else 0.))
        assert lateral == pytest.approx(0., abs=1.e-9)
        assert heading == pytest.approx(0., abs=1.e-9)


def test_shortened_forward_exit_keeps_the_clearance_check():
    start = [0., 0., 0.]
    route = dict(direction="forward", path=[start, [1.15, 0., 0.]],
                 curvature_m_inv=0., arc_length_m=1.15)
    blocked = SimpleNamespace(covers_footprint=lambda pose, _hull: pose[0] < .8)
    with pytest.raises(RuntimeError, match="clearance"):
        shorter_exit(route, 1.0, blocked, [(-.3, -.3), (.3, .3)])
