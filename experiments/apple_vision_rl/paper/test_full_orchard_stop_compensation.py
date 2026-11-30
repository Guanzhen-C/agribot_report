"""Retain original arm evidence and compare only distinct proposed goals."""

import math

import pytest

from .full_orchard_stop_compensation import candidates, translated_goal


def test_shift_is_forward_on_either_side_of_the_orchard():
    assert translated_goal([3., 4., 0.], -.08) == [3.08, 4., 0.]
    assert translated_goal([3., 4., math.pi], -.08) == pytest.approx([2.92, 4., math.pi])


def test_only_new_not_previously_robust_nominal_goals_are_retested():
    def evidence(site, side):
        park = dict(pose=[3., 4., 0.], arc_m=10.)
        act = dict(park=park, state="complete_chain_found",
                   perturbations=[dict(labels=[1]*4 if i == side else [0]*4) for i in (0, 1)])
        return dict(site=site, tree=1, parks=[act], passing=[act])

    west, ready = evidence("a", 1), evidence("b", 0)
    bias = dict(median_m=-.08, perturbation=0)
    reports = [dict(results=[west, ready])]
    yes = candidates(reports, {"a", "b"}, bias, lambda *_: .07)
    assert set(yes) == {"a"}
    assert yes["a"][0]["pose"] == [3.08, 4., 0.]
    assert yes["a"][0]["nominal_arm_park"] == [3., 4., 0.]
    assert candidates(reports, {"a", "b"}, bias, lambda *_: None) == {}
