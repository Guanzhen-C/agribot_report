import numpy as np
import pytest
import torch

from . import orchard_risk_holdout as holdout
from . import orchard_risk_observation as risk


@pytest.mark.parametrize("now,bilateral", [(False, False), (False, True), (True, False), (True, True)])
def test_factorized_gain_matches_paired_cost(now, bilateral):
    actual = risk.loss(now, bilateral)-risk.loss(not now, bilateral)
    assert risk.conditional_gain(now, 1., float(bilateral)) == actual
    assert risk.conditional_gain(now, 0., float(bilateral)) == 0.


def fixed_head(outputs):
    head = torch.nn.Linear(15, len(outputs))
    with torch.no_grad():
        head.weight.zero_()
        head.bias.copy_(torch.tensor(outputs))
    return head.eval()


def description(center):
    shape = dict(loss=0., radius_mm=1.80, center_mm=center, normal_support=1.)
    return dict(available={risk.ROBUST: dict(profile=[shape], geometry=shape)})


@pytest.fixture
def bundle():
    return dict(calibration=dict(bias_mm=0., width_mm=.08), center=torch.zeros(15), scale=torch.ones(15),
                constant=0., factorized=[fixed_head([9., -9.])], nets=[fixed_head([0., 0., 0., 0., 0.])],
                extra_upper_s=2., tail_upper_s=2.)


def test_cost_rule_is_not_an_actuation_gate_and_requires_clock_room(bundle):
    assert not risk.approved(None) and not risk.approved(.79999) and risk.approved(.80)
    for duration, room in ((1., False), (float("nan"), True), (-1., True)):
        assert not any(d["request"] for d in risk.choose(description(0.), bundle, room, duration)[1].values())
    decisions = risk.choose(description(0.), bundle, True, 1.)[1]
    assert decisions["factorized_gain"]["request"] and decisions["always_checked"]["request"]
    assert not decisions["static_risk"]["request"]
    assert not risk.choose(description(0.), bundle, True, 60.)[1]["factorized_gain"]["request"]


def test_no_future_pixel_or_label_leaks_to_request(bundle):
    common = dict(key="station:00", tree=11, status="usable", prefix_sim_s=2., extra_sim_s=1., tail_sim_s=1.)
    a = common | dict(contact=False, profiles=dict(short=description(0.), long=description(.8)))
    b = common | dict(contact=True, profiles=dict(short=description(0.), long=description(0.)))
    ra, rb = tuple(risk.evaluate((a,b), bundle))
    changing = "factorized_gain"
    assert ra["policies"][changing]["request"] == rb["policies"][changing]["request"] is True
    assert ra["policies"][changing]["value"] == rb["policies"][changing]["value"]
    assert ra["policies"][changing]["cost"] == pytest.approx(.08)
    assert ra["policies"]["static_risk"]["cost"] == 4.


def test_missing_physical_outcome_retained_but_not_used_as_a_miss(bundle):
    missing = dict(key="station:00", tree=11, status="not_measured", contact=None)
    result = risk.summary(list(risk.evaluate([missing], bundle)))
    assert result["assigned"] == 1 and not result["usable_trees"]
    assert result["statuses"] == {"not_measured": 1}
    assert all(v["macro_cost"] is None for v in result["methods"].values())


def test_holdout_brackets_both_sides_of_the_physical_boundary():
    assert len({tag for group in holdout.PROBES.values() for tag,_ in group}) == 4
    for group in holdout.PROBES.values():
        assert {r for _,r in group} == set(holdout.RADII)
        for tag, r in group:
            rows = holdout.assignment(tag, r)
            assert [q["index"] for q in rows] == list(range(4))
            assert {q["short_m"] for q in rows} == {holdout.SHORT}
            offsets = sorted(q["lateral_mm"] for q in rows)
            assert np.allclose(offsets, [-v for v in offsets[::-1]])
