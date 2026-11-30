import math

import numpy as np
from scipy.spatial import cKDTree

from .full_orchard_rolling_campaign import lane_gap, same_park, select_batch, visit_status


def test_visit_status_keeps_unreached_targets_pending():
    legs = [dict(harvest=dict(pose=[i+1, 0., 0.], arc_m=float(i+1), sites=[f"background_{i}"]))
            for i in range(4)]
    mission = dict(status="failed", error="refused by planner", events=[
        dict(event="collection_leg_verified", leg=1),
        dict(event="collection_leg_verified", leg=2),
        dict(event="following", phase="collection_003")])
    visits = visit_status(dict(legs=legs), mission,
                          [dict(site="background_0", route_complete=False)],
                          [dict(site="background_1", error="not settled")])
    assert [r["status"] for r in visits] == ["captured_partial_route", "pick_refused",
                                             "approach_aborted", "not_attempted"]
    assert [r["reason"] for r in visits] == [None, "not settled", "refused by planner", None]


def test_distinguishes_new_park_from_failed_and_opposite_lane():
    assert same_park([1., 2., -math.pi], [1.04, 2., math.pi])
    assert not same_park([1., 2., -math.pi], [1.17, 2., math.pi])
    assert not same_park([1., 2., 0.], [1., 2., math.pi])
    index = cKDTree([[4.2, 2.05], [4.2, 2.17]])
    assert math.isclose(lane_gap(index, np.array([math.pi, 0.]), [4.2, 2., 0.]), .17)
    assert lane_gap(index, np.array([math.pi, math.pi]), [4.2, 2., 0.]) is None


def test_selector_protects_spacing_even_if_native_planner_uses_alternative():
    def park(arc, rank):
        return dict(arc_m=arc, rank=rank)

    book = [dict(site="same_sector", tree=1, parks=[park(63., -.10)]),
            dict(site="too_close", tree=2, parks=[park(69., -.20), park(74., .0)]),
            dict(site="different_sector", tree=3, parks=[park(139., .02)]),
            dict(site="unknown", tree=4, parks=[])]
    chosen = select_batch(book, 3, 8.)
    assert [r["site"] for r in chosen] == ["too_close", "different_sector"]
    assert [p["arc_m"] for p in chosen[0]["parks"]] == [69., 74.]
