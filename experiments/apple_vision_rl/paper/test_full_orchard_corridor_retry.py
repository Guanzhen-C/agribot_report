import pytest

from . import full_orchard_corridor_retry as retry


def registered():
    goals = [[float(i), 0., 0.] for i in range(1, 24)]
    pick = dict(passes=[1, 2], goals=[*goals[:2], [2.5, 0., 0.]], harvest=dict(sites=[retry.SITE]))
    return dict(legs=[pick, dict(passes=list(range(3, 24)), goals=goals[2:], harvest=None)],
                fixed_waypoints=goals)


def test_split_preserves_original_pick_goals_and_order():
    spec = registered()
    legs = retry.isolated_legs(spec)
    assert legs[0] == spec["legs"][0]
    assert [p for leg in legs for p in leg["passes"]] == list(range(1, 24))
    assert [p for leg in legs[1:] for p in leg["goals"]] == spec["legs"][1]["goals"]
    assert legs[2]["passes"] == [5, 6]


def test_speed_profile_is_only_the_exact_signed_transit():
    spec = registered()
    staged = spec | dict(legs=retry.isolated_legs(spec),
                         corridor_retry=dict(waypoints=[5, 6], mppi=retry.CONTROL))
    assert retry.declared_phase(staged) == "collection_003"
    staged["corridor_retry"]["mppi"] = {"FollowPath.vx_max": .19}
    with pytest.raises(ValueError, match="signed private"):
        retry.declared_phase(staged)


def test_unbuffered_centerline_does_not_prove_lateral_clearance():
    class OpenStrip:
        config = {"resolution": .05}

        def __init__(self, width):
            self.width = width

        def covers_footprint(self, pose, _footprint):
            return abs(pose[1]) <= self.width

    path = [[i / 10, 0., 0.] for i in range(-25, 26)]
    assert retry.corridor_margin(path, 0., 0., [OpenStrip(.10)], [])["accepted"]
    assert not retry.corridor_margin(path, 0., 0., [OpenStrip(.05)], [])["accepted"]
