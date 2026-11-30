"""Distinguish actual arrival direction from arbitrary robust arm perturbations."""

import math

import numpy as np
import pytest

from .full_orchard_teacher_hints import arrival_sign, hints_for, measured_arrivals, prioritize


def test_arrival_bias_projects_onto_vehicle_heading_not_world_x():
    events = [dict(event="paper_parking_observed", requested_xy_yaw=[1., 2., yaw],
                   base_in_world=[1.-.08*math.cos(yaw), 2.-.08*math.sin(yaw), .10])
              for yaw in (0., math.pi, math.pi/2.)] * 2
    parks = {tuple(row["requested_xy_yaw"]) for row in events}
    result = arrival_sign(list(measured_arrivals(events, parks)))
    assert result["perturbation"] == 0
    assert result["same_side"] == 6
    assert result["median_m"] == pytest.approx(-.08)
    with pytest.raises(ValueError, match="No clear directional"):
        arrival_sign([dict(along_m=m) for m in [-.08, .08]*3])
    with pytest.raises(ValueError, match="does not belong"):
        list(measured_arrivals(events, set()))


def test_hints_require_exact_park_and_correct_perturbation():
    park = dict(arc_m=8., pose=[8., 3., 0.])
    alt = dict(arc_m=8., pose=[8., 3.01, 0.])

    def proof(pos, plus):
        return dict(park=pos, state="complete_chain_found", estimated_base=pos["pose"], angle=[-.3, -.2],
                    perturbations=[dict(labels=[1]*4 if i == plus else [0, None, None, None]) for i in range(2)])

    legs = [dict(harvest=park | dict(sites=["a", "b", "c"]))]
    report = dict(results=[dict(site="a", passing=[proof(park, 1)]), dict(site="b", passing=[proof(alt, 0)]),
                           dict(site="c", passing=[proof(park, 0)])])
    assert hints_for(legs, [report], 0) == {"c": dict(request=park["pose"], options=[dict(angle=(-.3, -.2),
                                                                                         checked_base=park["pose"])])}


def test_priority_tries_alternate_then_preserves_native_checks_without_duplicate():
    one, two = (0., -.2), (.6, -.4)
    baseline = [one + ([0., 0., 0.], "native-one"), two + ([0., 0., 0.], "native-two")]
    native = lambda *_: iter(baseline)
    frame = lambda *args: (np.array([1., 0., 0.]), "computed")
    angles = [dict(angle=(-.3, -.2)), dict(angle=one)]
    result = list(prioritize(native, frame, angles, [1., 2., 3.], [0., 0., 0.], [0., 0., 1.]))
    assert [r[:2] for r in result] == [(-.3, -.2), one, two]
    assert result[-1] == baseline[-1]
    np.testing.assert_allclose(result[0][2], [.965, 2., 3.])
