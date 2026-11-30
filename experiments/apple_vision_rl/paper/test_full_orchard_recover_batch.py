"""Recovery must preserve pending stations and all required route points."""

import pytest

from .full_orchard_recover_batch import remaining_stops
from .full_orchard_route import ordered_legs


def stop(sites, x):
    return dict(harvest=dict(sites=sites, pose=[x, 0., 0.], lead_in=[x-1.6, 0., 0.], arc_m=x))


def visit(site, status, x):
    return dict(site=site, status=status, park={"pose": [x, 0., 0.]})


def test_recovery_drops_completed_sites_and_the_same_failed_park_only():
    planned = [stop(["background_1", "background_2"], 4.),
               stop(["background_3"], 9.), stop(["background_4"], 15.),
               dict(harvest=None)]
    history = [visit("background_1", "approach_aborted", 4.03),
               visit("background_2", "captured_partial_route", 4.),
               visit("background_3", "captured_full_route", 8.5),
               visit("background_4", "pick_refused", 15.3)]
    parks, lead_ins, result = remaining_stops(planned, history)
    assert [r["decision"] for r in result] == ["same_park_failed", "pending", "already_collected", "pending"]
    assert [p["sites"] for p in parks] == [["background_2"], ["background_4"]]
    assert [p["pose"] for p in parks] == [[4., 0., 0.], [15., 0., 0.]]
    assert list(lead_ins) == ["background_2", "background_4"]
    assert all(value == pytest.approx(1.6) for value in lead_ins.values())
    assert all("lead_in" not in p for p in parks)
    fixed = [dict(waypoint=i, arc_m=float(i), pose=[i, 0., 0.]) for i in range(1, 24)]
    assert [i for leg in ordered_legs(fixed, parks) for i in leg["passes"]] == list(range(1, 24))


def test_recovery_does_not_silently_drop_an_existing_rejoin():
    leg = stop(["background_1"], 4.)
    leg["harvest"]["rejoin"] = [6., 0., 0.]
    with pytest.raises(ValueError, match="rejoin"):
        remaining_stops([leg], [])
