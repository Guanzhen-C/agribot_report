from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from .full_orchard_collect import ParkingPrecisionError
from .full_orchard_witnessed_unload import confirm


class Free:
    def __init__(self, clear=True):
        self.clear = clear

    def covers_footprint(self, pose, footprint):
        return self.clear


@pytest.fixture
def setup():
    pose = [-.096, 0., 0., 0., 0., 0., 1.]
    stop = dict(event="collection_wheel_brake_witness", requested_pose=[0., 0., 0.],
                base_in_world=pose, stamp=506.566)
    mission = SimpleNamespace(manifest={"pickup_yaw_tolerance_rad": .15}, report={"events":[stop]}, event=Mock())
    return mission, stop


def stopped(position, time=508.5):
    return dict(base_in_world=[position, 0., 0., 0., 0., 0., 1.], drive_stamp_sec=time)


def check(mission, raw, goal=(0., 0., 0.), low=True):
    return confirm(None, mission, goal, (Free(), Free(low)), (), raw)


def test_small_witnessed_shift_requalifies_without_changing_the_nominal_park(setup):
    mission, _ = setup
    observation = stopped(-.101)
    raw = Mock(side_effect=ParkingPrecisionError(observation, .101, .058))
    verified = check(mission, raw)
    assert verified["base_in_world"] == observation["base_in_world"]
    assert verified["parking_review"]["nominal_error_m"] == pytest.approx(.101)
    raw.assert_called_once_with(None, mission, [0., 0., 0.])
    assert mission.event.call_args.kwargs["nominal_error_m"] == pytest.approx(.101)
    assert mission.event.call_args.kwargs["requalified"] is True


def test_already_requalified_first_observation_still_checks_original_goal(setup):
    mission, witness = setup
    witness["base_in_world"][0] = -.115
    observation = stopped(-.12)
    raw = Mock(side_effect=ParkingPrecisionError(observation, .12, .058))
    assert check(mission, raw, goal=(-.115, 0., 0.))["base_in_world"] == observation["base_in_world"]
    raw.assert_called_once_with(None, mission, [0., 0., 0.])


@pytest.mark.parametrize("position,time,goal,low", [
    (-.145, 507., (0., 0., 0.), True),
    (-.131, 507., (0., 0., 0.), True),
    (-.101, 515., (0., 0., 0.), True),
    (-.101, 507., (.05, 0., 0.), True),
    (-.101, 507., (0., 0., 0.), False),
])
def test_no_delete_witness_if_stop_is_not_still_fresh_or_clear(setup, position, time, goal, low):
    mission, _ = setup
    observation = stopped(position, time)
    with pytest.raises(RuntimeError):
        check(mission, Mock(side_effect=ParkingPrecisionError(observation, abs(position), 0.)), goal, low)
    mission.event.assert_not_called()
