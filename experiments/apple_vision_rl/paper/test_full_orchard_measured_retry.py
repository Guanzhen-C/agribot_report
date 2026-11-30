import pytest

from .full_orchard_measured_retry import spaced, verified_angles


def test_a_new_direction_requires_a_complete_native_chain_at_the_exact_measured_pose():
    case = dict(site="background_5", run="/original", request=[1., 2., 0.],
                raw={"base_in_world": [1., 2., .03, 0., 0., 0., 1.]},
                proposed=[[.15, -.1]], excluded_angles=[[.15, -.2]])
    result = dict(site=case["site"], run=case["run"], registered_request=case["request"],
                  measured_base=case["raw"]["base_in_world"],
                  tested=[dict(angle=[.15, -.1], labels=[1, 1, 1, 1])], passing=[[.15, -.1]])
    assert verified_angles(case, result) == [(.15, -.1)]
    with pytest.raises(ValueError, match="complete native chain"):
        verified_angles(case | {"excluded_angles": [[.15, -.1]]}, result)
    with pytest.raises(ValueError, match="complete native chain"):
        verified_angles(case, result | {"tested": [dict(angle=[.15, -.1], labels=[1, 1, 0, 1])]})
    with pytest.raises(ValueError, match="exact measured stop"):
        verified_angles(case, result | {"measured_base": [1., 2., .08, 0., 0., 0., 1.]})


def test_close_stations_are_deferred_not_lost_or_inserted_in_the_same_pass():
    rows = [({"arc_m": value}, site, 1.6, []) for value, site in ((21., "c"), (7., "a"), (9.2, "b"))]
    result, remaining = spaced(rows)
    assert [r[1] for r in result] == ["a", "c"]
    assert remaining == ["b"]
