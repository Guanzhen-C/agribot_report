from .full_orchard_curve_guides import menus, samples_on


def test_via_sampling_uses_distance_and_leaves_ends_for_required_points():
    path = [[x, 0., 0.] for x in (0., .1, .2, .3, 2., 3., 4., 5., 6.)]
    assert samples_on(path, [.01, .35, .5, .98]) == [[2., 0., 0.], [3., 0., 0.]]
    found = menus(path, [3., 0., 0.])
    assert found and all(v[0]<3. for option in found for v in option["before_one"])
    assert all(v[0]>3. for option in found for v in option["before_two"])
