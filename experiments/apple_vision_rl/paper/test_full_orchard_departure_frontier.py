import math
from types import SimpleNamespace

import pytest

from .full_orchard_departure_frontier import (
    body_shift, departure_starts, materialize, native_leg, pack, shifted,
)


def open_field(block=None):
    return SimpleNamespace(config={"resolution": .05}, covers_footprint=lambda pose, footprint: not (
        block is not None and abs(pose[0]-block) < .01))


def sample(site, arc, x, tree, guide=None):
    return dict(site=site, park=dict(arc_m=arc, pose=[x, 0., 0.]), guide=guide, tree=tree, lead_m=1.6)


def test_body_departure_drift_transfers_in_the_car_frame():
    shift = body_shift([1., 2., math.pi/2], [1.2, 2.1, math.pi/2+.05])
    assert shift == pytest.approx([.1, -.2, .05])
    assert shifted([2., 3., math.pi], shift) == pytest.approx([1.9, 3.2, -math.pi+.05])


def test_departure_checks_exact_request_forecast_and_measured_drift():
    park = {"pose": [2., 0., 0.]}
    bases = [[1.9, 0., .1, 0., 0., 0., 1.], [2., 0., .1, 0., 0., 0., 1.]]
    starts = departure_starts(park, bases, [[0., .2, 0.]])
    assert set(starts) == {(2., 0., 0.), (1.9, 0., 0.), (1.9, .2, 0.), (2., .2, 0.)}
    with pytest.raises(ValueError, match="base pose"):
        departure_starts(park, [[2., 0., 0., 0., 0., 0., 0.]], [])


def test_native_acceptance_does_not_override_projected_wood():
    tried = []

    def query(start, goals):
        tried.append(start)
        return [start, [1., 0., 0.], goals[-1]], "succeeded", .02

    starts = [[0., 0., 0.], [.1, 0., 0.]]
    goals = [[4., 0., 0.]]
    ok, records = native_leg(query, starts, goals, (open_field(), open_field(1.)), [], departure=True)
    assert not ok and tried == starts[:1]
    assert records[0]["native"]["accepted"]
    assert records[0]["head"]["blocked"] == [None, [1., 0., 0.]]
    ok, records = native_leg(query, starts, goals, (open_field(), open_field()), [], departure=True)
    assert ok and len(records) == 2


def test_rejoin_is_before_next_original_waypoint_and_next_pickup():
    anchors = [dict(waypoint=i, arc_m=x, pose=[float(x), 0., 0.]) for i, x in enumerate((10, 20, 30), 1)]
    guide = [16.5, 0., 0.]
    a = sample("background_1", 15, 15., 1, guide=guide)
    b = sample("background_2", 24, 24., 2)
    legs, selected = materialize(anchors, [b, a], open_field(), [])
    assert selected == [a, b]
    assert [i for leg in legs for i in leg["passes"]] == [1, 2, 3]
    assert legs[1]["goals"] == [guide, anchors[1]["pose"], [22.4, 0., 0.], [24., 0., 0.]]
    assert legs[0]["harvest"]["rejoin"] == guide
    assert legs[-1]["goals"] == [anchors[-1]["pose"]]


def test_incompatible_pair_preserves_each_eligible_singleton():
    a, b, c = [sample(str(i), i*15, float(i*15), i) for i in (1, 2, 3)]

    def check(group):
        return len(group) == 1 or c in group

    groups, deferred = pack([a, b, c], 3, check)
    assert groups == [[a, c], [b]] and deferred == []
