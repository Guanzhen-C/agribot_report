import math

from experiments.apple_vision_rl.paper.full_orchard_collect import check_rejoin, rejoin_displacement
from experiments.apple_vision_rl.paper.full_orchard_route_first_recover import key, new_guides


class DummyMap:
    def __init__(self, free):
        self.free = free

    def covers_footprint(self, pose, footprint):
        return self.free(pose)


def test_route_recovery_keeps_prior_rejected_guides_out_without_discarding_real_constraints():
    base = [0., 0., 0.]
    duplicate = [1.8, 0., 0.]
    captured = [1.55, .21, .10]
    behind, wide = [-2., 0., 0.], [1.7, 1.3, 0.]
    fields = DummyMap(lambda _: True), DummyMap(lambda pose: pose[1] >= 0.0)
    original = lambda *_: iter((behind, captured, duplicate, wide))
    values = list(new_guides(original, base, [duplicate], base, 2.4, [], fields, None))
    assert values[0] == captured
    assert len({key(p) for p in values}) == len(values)
    assert all(key(p) != key(duplicate) for p in values)
    for pose in values:
        check_rejoin(base, pose, fields[0], None)
        assert math.dist(base[:2], pose[:2]) <= 2.4
        assert pose[1] >= 0.0 and rejoin_displacement(base, pose)[0] > 0.


def test_previously_rejected_guide_only_applies_to_the_same_parking_pose():
    old_park, new_park, captured = [0., 0., 0.], [0., .08, 0.], [1.6, 0., 0.]
    grid = DummyMap(lambda _: True)
    actual = list(new_guides(lambda *_: iter([captured]), old_park, [captured], new_park, 1.9,
                             [], (grid, grid), None))
    assert actual[0] == captured
