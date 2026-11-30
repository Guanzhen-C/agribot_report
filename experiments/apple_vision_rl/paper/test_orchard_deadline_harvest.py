"""Timing boundaries and measured stillness regressions for the orchard experiment."""

import unittest

from .orchard_deadline_harvest import contact_budget
from .orchard_rolling_settle import StillWindow


class ContactDeadlineTests(unittest.TestCase):
    def test_oldest_anchor_controls_every_phase(self):
        self.assertTrue(contact_budget([1_000_000_000,3_000_000_000],9_000_000_000,2.)["admitted"])
        self.assertFalse(contact_budget([1_000_000_000,3_000_000_000],9_000_000_001,2.)["admitted"])
        self.assertTrue(contact_budget([3_000_000_000],9_000_000_001,2.)["admitted"])

    def test_bad_clock_and_reservation_fail(self):
        for stamps, now, reserve in (([],100,1.),([2,2],20,1.),([3,2],20,1.),
                                     ([2,30],20,1.),([2,3],20,float("nan")),([2,3],20,-1.)):
            with self.subTest(stamps=stamps,reserve=reserve), self.assertRaises(ValueError):
                contact_budget(stamps,now,reserve)

    def test_reject_before_second_picture_if_lifetime_already_short(self):
        row = contact_budget([5_000_000_000],7_500_000_000,8.8)
        self.assertFalse(row["admitted"])
        self.assertAlmostEqual(row["slack_s"],-1.3)


class StillWindowTests(unittest.TestCase):
    def sample(self, stamp, speed=.02, yaw=.04):
        return dict(stamp=stamp,base_speed=speed,base_yaw_rate=yaw)

    def stable(self):
        window = StillWindow()
        for t in (4.,4.1,4.2,4.3):
            window.update(self.sample(t))
        return window

    def test_match_real_current_sample(self):
        window = self.stable()
        self.assertTrue(window.covers(4_350_000_000,4.3))
        self.assertFalse(window.covers(4_350_000_000,4.2))
        self.assertFalse(window.covers(4_460_000_000,4.3))
        self.assertFalse(window.covers(4_299_999_999,4.3))

    def test_discontinuity_restarts_window(self):
        for reading in (self.sample(4.45),self.sample(3.9),self.sample(4.4,.036),
                        self.sample(4.4,yaw=-.051),self.sample(4.4,float("nan"))):
            with self.subTest(reading=reading):
                window = self.stable()
                window.update(reading)
                self.assertFalse(window.covers(round(reading["stamp"]*1e9),reading["stamp"]))

    def test_source_wall_epoch_must_not_be_compared_with_local_simulation_time(self):
        window = StillWindow()
        start = 1_795_220_000
        for delta in (0.,.1,.2,.3,.4):
            window.update(self.sample(start+delta))
        self.assertTrue(window.covers(round((start+.43)*1e9),start+.4))
        self.assertFalse(window.covers(53_300_000_000,start+.4))

    def test_motion_is_not_forgotten_when_robot_stops_again(self):
        window = self.stable()
        window.update(self.sample(4.4,yaw=.051))
        for t in (4.5,4.6,4.7):
            window.update(self.sample(t))
            self.assertFalse(window.covers(round(t*1e9),t))
        window.update(self.sample(4.8))
        self.assertTrue(window.covers(4_800_000_000,4.8))
