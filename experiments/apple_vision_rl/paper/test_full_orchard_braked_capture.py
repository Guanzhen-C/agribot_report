import io
import json

import pytest

from .full_orchard_braked_capture import WheelWitness


def sample(stamp, **overrides):
    return dict(sim_s=stamp, enabled=True, motor_ok=True, drive_seen=True, front_brake=True,
                zero_cmd=True, vx_cmd=0., fmax_nm=[40., 40., 200., 200.],
                target_radps=[0., 0., 0., 0.]) | overrides


def witness(*rows):
    return WheelWitness(io.StringIO("".join(json.dumps(x)+"\n" for x in rows)))


def test_read_multiple_stops_without_reopening_trace():
    first, second = sample(1.), sample(5.01)
    monitor = witness(sample(.84, front_brake=False), first, sample(1.2), second)
    assert monitor.at_stop(1.) == first
    assert monitor.at_stop(5.) == second


@pytest.mark.parametrize("changes", [dict(front_brake=False), dict(motor_ok=False), dict(enabled=False),
                                     dict(drive_seen=False), dict(zero_cmd=False), dict(vx_cmd=.05),
                                     dict(fmax_nm=[40., 0., 200., 200.]), dict(target_radps=[0., 1.])])
def test_a_stopped_pick_requires_working_brakes_and_zero_drive(changes):
    with pytest.raises(RuntimeError):
        witness(sample(4., **changes)).at_stop(4.)


def test_stale_brake_state_cannot_confirm_arrival():
    with pytest.raises(RuntimeError, match="Missing wheel-brake evidence"):
        witness(sample(3.8)).at_stop(4.)
