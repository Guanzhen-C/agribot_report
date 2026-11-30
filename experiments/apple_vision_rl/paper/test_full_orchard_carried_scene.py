import pytest

from .full_orchard_carried_scene import carried_before, tray_slot


def event(kind, time, site="original_1", **extra):
    model = "m1" if site == "original_1" else "m2"
    return dict(event=kind, sim_time=time, site=site, model=model, **extra)


def before(mission, harvest, stamp=10.):
    return carried_before(dict(events=mission), dict(events=harvest), {"original_1":"m1", "original_2":"m2"}, stamp)


def test_reconstructs_only_prior_unloaded_or_retained_actual_models():
    motion = [event("collection_pick_verified", 3.),
              event("collection_pick_verified", 6., "original_2"),
              event("collection_simulation_unloaded", 7., "original_2")]
    arm = [event("released_fruit_position", 1., center_in_base=[-.01, .02, .245]),
           event("fruit_deposited", 2.),
           event("released_fruit_position", 4., "original_2", center_in_base=[-.05, -.03, .245]),
           event("fruit_deposited", 5., "original_2")]
    assert before(motion, arm) == [dict(site="original_1", model="m1", center_in_base=[-.01, .02, .245], release_sec=1.)]
    assert before(motion, arm, 2.5) == []
    assert tray_slot(1) == [-.06, 0., .38]


def test_release_alone_or_outside_tray_does_not_register_proxy():
    passed = [event("collection_pick_verified", 3.)]
    release = [event("released_fruit_position", 1., center_in_base=[-.01, .02, .245])]
    with pytest.raises(ValueError, match="deposited custody"):
        before(passed, release)
    release[0]["center_in_base"][0] = -.19
    with pytest.raises(ValueError, match="inside"):
        before(passed, release+[event("fruit_deposited", 2.)])
    with pytest.raises(ValueError, match="free slot"):
        tray_slot(3)
