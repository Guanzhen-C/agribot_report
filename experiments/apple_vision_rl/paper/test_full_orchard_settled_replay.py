from .full_orchard_settled_replay import StillWindow


def record(stamp, x=12., yaw_rate=.009):
    return dict(stamp=stamp, base_speed=.010, base_yaw_rate=yaw_rate, base_in_world=[x, 5., .03, 0., 0., 0., 1.])


def test_sustained_stop_cannot_be_inferred_from_a_repeated_sample():
    tracker = StillWindow()
    for _ in range(20):
        assert not tracker.add(record(5.))
    for k in range(1, 7):
        assert not tracker.add(record(5.+.1*k))
    assert tracker.add(record(5.7))


def test_moving_or_drifting_feedback_restarts_the_verified_hold():
    tracker = StillWindow()
    for i in range(7):
        assert not tracker.add(record(30.+i*.1))
    assert not tracker.add(record(30.7,yaw_rate=.035))
    for i in range(5):
        assert not tracker.add(record(30.8+i*.1))
    assert not tracker.add(record(31.3,x=12.008))
    assert not tracker.add(record(31.7,x=12.008))
    for i in range(1,7):
        assert not tracker.add(record(31.7+i*.1,x=12.008))
    assert tracker.add(record(32.4,x=12.008))
