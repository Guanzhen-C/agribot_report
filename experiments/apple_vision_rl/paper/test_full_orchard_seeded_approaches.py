from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from .chain_oracle import NoPlan
from .full_orchard_seeded_approaches import base_seeds, trial


def test_an_alternate_seed_does_not_replace_a_measured_transition_start():
    start, measured, nearby = object(), object(), object()
    ik = Mock(return_value="checked")
    solve = base_seeds(ik, start, [nearby])
    assert solve("position", "orientation", measured) == "checked"
    ik.assert_called_once_with("position", "orientation", measured)


def test_native_nearby_seed_fallback_still_uses_same_collision_checked_ik():
    start, first, second = object(), object(), object()
    ik = Mock(side_effect=[NoPlan("initial guess failed"), "checked"])
    solve = base_seeds(ik, start, [first, second])
    assert solve("position", "orientation", start) == "checked"
    assert ik.call_args_list == [call("position", "orientation", first), call("position", "orientation", second)]

    ik.reset_mock(side_effect=True)
    ik.side_effect = NoPlan("all configurations rejected")
    with pytest.raises(NoPlan):
        solve("position", "orientation", start)
    assert ik.call_args_list[-1] == call("position", "orientation", start)


def test_passing_nominal_does_not_certify_a_bad_arrival(monkeypatch):
    monkeypatch.setattr("experiments.apple_vision_rl.paper.full_orchard_seeded_approaches.transport_angle",
                        lambda *args: (0., 0.))
    calls, configure = Mock(), Mock()
    oracle = SimpleNamespace(grasp=None, shoulder=None, stem=None, ik_sec=.32, check=calls)
    calls.side_effect = ([dict(labels=[1, 1, 1, 1]), dict(labels=[1, 0, None, None])]+
                         [dict(labels=[0, None, None, None])]*4)
    outcomes = trial(oracle, ["nominal", "arrival", "band", "unused"], configure, .015, [[1.,0.,0.]], [])
    assert not any(record["passed"] for record in outcomes)
    assert [r["base"] for r in outcomes[0]["stages"]] == ["nominal", "arrival"]
    assert oracle.ik_sec == .32
