from .full_orchard_before_first_recovery import corner_prefix


def test_corner_requires_both_required_points_even_if_already_near_the_second():
    one, two = (1., 0., 0.), (5., 0., 0.)
    path = [two, one, (2., 0., 0.), two, (7., 0., 0.)]
    assert corner_prefix(path, [one, two], 2) == path[:4]
    assert corner_prefix(path[:3], [one, two], 2) == []
