from types import SimpleNamespace
import unittest

import numpy as np

from .fit_continuous_launch_balance import launch_anchors, selected_batches, totals, INVALID_MM


def window(stamp, m):
    action = np.zeros((16,7))
    action[:,0] = m
    return SimpleNamespace(stamp_ns=stamp,actions=action)


class LaunchBalanceTests(unittest.TestCase):
    def test_first_measured_departure_not_planning_event_defines_launch(self):
        start_pose = np.r_[.6,0.,.66,0.,0.,0.,1.,.0178]
        tape = [dict(t_ns=s,measured=start_pose+np.r_[d,0.,0.,0.,0.,0.,0.,0.])
                for s,d in [(1_000_000_000,0.),(1_200_000_000,.002),(1_600_000_000,.005)]]
        data = [window(1_000_000_000,.002),window(1_200_000_000,.002),window(1_400_000_000,0.),
                window(1_700_000_000,.002),window(3_000_000_000,.002)]
        oracle = [(1_000_000_000,"PREGRASP"),(2_000_000_000,"ADVANCE")]
        self.assertEqual(launch_anchors(tape,data,oracle),{1_200_000_000,1_700_000_000})

    def test_deterministic_still_schedule_is_identical_and_only_half_moving_slots_change(self):
        train = [dict(launch={2},instruction="move",windows=[window(1,0.),window(2,.002),window(3,.003)])]
        left, right = (list(selected_batches(train,12,mode)) for mode in (False,True))
        key = lambda batch:[w.stamp_ns for w,_ in batch]
        self.assertEqual(len(left),len(right))
        for i,(a,b) in enumerate(zip(left,right,strict=True)):
            self.assertEqual(key(a)[1],key(b)[1])
            self.assertEqual(key(b)[0],2 if i%2==0 else key(a)[0])

    def test_rejected_launches_are_not_removed_from_endpoint_error(self):
        result = totals(dict(a=dict(records=[dict(launch_projection_mm=12.,prefix_endpoint_error_mm=8.),
                                              dict(launch_projection_mm=-3.,prefix_endpoint_error_mm=None)])))
        self.assertEqual(result,dict(windows=2,valid=1,penalized_mm=(8.+INVALID_MM)/2.,toward=1))
