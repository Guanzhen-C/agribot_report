from math import pi

from .full_orchard_diverse_parks import diverse, nominations


def test_cheap_pose_neighbours_do_not_fill_every_early_slot():
    same_neighbourhood = [(i*.01, [p, 0., pi], "near") for i, p in enumerate((0., .02, .04, .06))]
    distant = (.3, [.5, 0., pi], "far")
    assert list(diverse([*same_neighbourhood, distant]))[:3] == [same_neighbourhood[0], distant, same_neighbourhood[1]]


def test_historical_park_and_wrapped_yaw_do_not_spend_the_new_pose_budget():
    original = [4., 3., -pi]
    first = (.1, [4.01, 3., pi], "duplicate")
    second = (.2, [4.18, 3., pi], "new")
    third = (.3, [4.5, 3., pi], "another")
    assert list(nominations([first, second, third], [original], 1)) == [second]
