from types import SimpleNamespace
import time

import pytest

from .full_orchard_collect import OptionalStopUnreached
from .full_orchard_terminal_guard import (
    CancellationUnconfirmed, TerminalApproach, add_monitor, cancellation_confirmed,
)


def read(guard, stamp, distance, yaw=.20, final=True):
    return guard.observe(stamp, distance, yaw, final, .10, .15)


def test_close_miss_retires_before_the_larger_existing_skip_limit():
    guard = TerminalApproach()
    assert read(guard, 0., .26) is None
    assert read(guard, 1., .17) is None
    assert read(guard, 2., .22) is None
    assert read(guard, 3., .25) == "retreat_within_optional_park"


def test_stalled_optional_stop_requires_a_full_window_without_progress():
    guard = TerminalApproach()
    assert read(guard, 20., .22) is None
    for stamp in range(21, 25):
        assert read(guard, stamp, .23) is None
    assert read(guard, 25., .17) is None
    for stamp in range(26, 31):
        assert read(guard, stamp, .18) is None
    assert read(guard, 31., .16) == "no_progress_within_optional_park"


def test_does_not_cancel_before_intermediate_points_or_at_valid_parking_pose():
    guard = TerminalApproach()
    assert read(guard, 0., .21, final=False) is None
    assert read(guard, 10., .21, final=True) is None
    assert read(guard, 18., .08, yaw=.08, final=True) is None
    assert read(guard, 19., .18, yaw=.20, final=True) is None


def test_forgets_old_proximity_after_wrong_heading_invalid_data_clock_reset_or_gap():
    for stamp, distance, yaw in [(6., .2, .4), (6., float("nan"), .20), (1., .2, .20), (6., .2, .20)]:
        guard = TerminalApproach()
        assert read(guard, 2., .18) is None
        assert read(guard, stamp, distance, yaw=yaw) is None
        assert read(guard, 7., .25) is None


def test_must_confirm_the_same_goal_was_canceled_and_not_active():
    retired = SimpleNamespace(goal_id=SimpleNamespace(uuid=[1, 2]))
    other = SimpleNamespace(goal_id=SimpleNamespace(uuid=[2, 1]))
    response = SimpleNamespace(goals_canceling=[other, retired])
    assert cancellation_confirmed(response, retired, 5, 5, None)
    assert not cancellation_confirmed(response, retired, 4, 5, None)
    assert not cancellation_confirmed(response, retired, 5, 5, retired)
    response.goals_canceling = [other]
    assert not cancellation_confirmed(response, retired, 5, 5, None)


@pytest.mark.parametrize("acknowledge", [True, False])
def test_guarded_follow_only_continues_after_action_cancel_ack(acknowledge):
    from action_msgs.msg import GoalStatus
    from agribot_hil_apple.navigation import ControllerPathError
    from nav_msgs.msg import Odometry

    class Action:
        goal_id = SimpleNamespace(uuid=[3, 7])

        def cancel_goal_async(self):
            return SimpleNamespace(goals_canceling=[self] if acknowledge else [])

        def get_result_async(self):
            return SimpleNamespace(status=GoalStatus.STATUS_CANCELED)

    class Navigator:
        def __init__(self):
            self.optional_stop = [0., 0., 0.]
            self.route_points = [[-2., 0., 0.], self.optional_stop]
            self.route_index = 1
            self.pose = Odometry()
            self.pose.pose.pose.orientation.w = 1.
            self.collection_stop_tolerances = (.10, .15)
            self.ready = True
            self.stamp = 0.
            self.active_goal = None
            self.stopped = self.destroyed = False
            self.events = []

        def create_timer(self, period, callback):
            self.callback = callback
            return callback

        def destroy_timer(self, timer):
            assert timer is self.callback
            self.destroyed = True

        def get_clock(self):
            return SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=int(self.stamp*1.e9)))

        def follow(self, path, timeout):
            self.active_goal = Action()
            for self.stamp, x in enumerate((.24, .16, .19, .25)):
                self.last_pose_receipt = time.monotonic()
                self.pose.pose.pose.position.x = x
                self.callback()
            self.active_goal = None
            raise ControllerPathError("controller did not reach optional park")

        def wait(self, result, timeout):
            return result

        def stop(self):
            self.stopped = True

        def collection_stop_event(self, **data):
            self.events.append(data)

    nav = add_monitor(Navigator)()
    with pytest.raises(OptionalStopUnreached if acknowledge else CancellationUnconfirmed):
        nav.follow(None)
    assert nav.destroyed and nav.stopped == acknowledge
    if acknowledge:
        assert nav.events[0]["reason"] == "retreat_within_optional_park"
    else:
        assert not nav.events
