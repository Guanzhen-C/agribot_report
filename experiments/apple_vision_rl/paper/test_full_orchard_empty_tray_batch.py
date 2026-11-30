from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from . import full_orchard_empty_tray_batch as batch
from .full_orchard_collect import UNLOAD_MODE


def mission():
    arm = SimpleNamespace(parking_engaged=True, report={"harvested": [], "held_fruit": None})
    return SimpleNamespace(manifest={"maximum_harvest_count": 3},
                           report={"physical_can": False, "captures": []}, harvester=arm, event=Mock())


def test_batch_permits_one_original_fruit_at_each_stopped_fixture():
    spec = dict(empty_tray_policy=batch.POLICY, unload_mode=UNLOAD_MODE,
                legs=[{"harvest": {"sites": ["background_613"]}}, {"harvest": None},
                      {"harvest": {"sites": ["background_807"]}}])
    assert batch.batch_sites(spec) == ["background_613", "background_807"]
    spec["legs"][0]["harvest"]["sites"].append("background_326")
    with pytest.raises(ValueError, match="one original fruit"):
        batch.batch_sites(spec)


def test_single_item_limit_restores_stock_setting_even_on_failure():
    current = mission()
    stock = current.manifest
    with pytest.raises(ValueError, match="fixture lost"):
        with batch.single_item_limit(current, True):
            assert current.manifest["maximum_harvest_count"] == 1
            assert stock["maximum_harvest_count"] == 3
            raise ValueError("fixture lost")
    assert current.manifest is stock


def test_lower_limit_refuses_physical_can_and_no_unload_permission():
    current = mission()
    for connected, allowed in [(True, True), (False, False)]:
        current.report["physical_can"] = connected
        with pytest.raises(RuntimeError, match="private simulator"):
            with batch.single_item_limit(current, allowed):
                pytest.fail("unsafe carry limit")


def test_later_pick_requires_visible_removal_of_each_confirmed_item():
    current = mission()
    base = [1., -2., .03, 0., 0., 0., 1.]
    obs = dict(fruits=[], drive_stamp_sec=51.5, stamp=51.5, base_in_world=base)
    now = obs | dict(stamp=52.)
    with batch.single_item_limit(current, True):
        batch.verify_empty_tray(current, "background_613", obs)
        current.report["captures"].append(dict(model="harvest_apple_1", site="background_613"))
        with pytest.raises(RuntimeError, match="removed"):
            batch.verify_empty_tray(current, "background_807", obs)
        current.report["unloads"] = [dict(model="harvest_apple_1", site="background_613",
                                          mode=UNLOAD_MODE, inside_tray=True)]
        current.harvester.wait_observation = Mock(return_value=now | {"fruits": [{"model": "harvest_apple_1"}]})
        with pytest.raises(RuntimeError, match="removed"):
            batch.verify_empty_tray(current, "background_807", obs)
        current.harvester.wait_observation.return_value = now
        batch.verify_empty_tray(current, "background_807", obs | {"fruits": [{"model": "harvest_apple_1"}]})
    current.event.assert_called_with("collection_empty_tray_verified", site="background_807",
                                     unloads=["harvest_apple_1"], drive_stamp_sec=51.5, observation_sim_sec=52.)


def test_new_tray_scan_must_advance_and_stay_at_the_same_park():
    current = mission()
    current.report["captures"] = [dict(model="harvest_apple_1", site="background_613")]
    current.report["unloads"] = [dict(model="harvest_apple_1", site="background_613",
                                      mode=UNLOAD_MODE, inside_tray=True)]
    original = dict(fruits=[], drive_stamp_sec=5., stamp=5., base_in_world=[1., -2., .03, 0., 0., 0., 1.])
    shifted = original | dict(stamp=5.8, base_in_world=[1.05, -2., .03, 0., 0., 0., 1.])
    with batch.single_item_limit(current, True):
        for refused in (original, shifted):
            current.harvester.wait_observation = Mock(return_value=refused)
            with pytest.raises(RuntimeError, match="same braked pose"):
                batch.verify_empty_tray(current, "background_807", original)
    current.event.assert_not_called()
