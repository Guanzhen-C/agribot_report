import unittest
from types import SimpleNamespace

import numpy as np

from .continuous_chunk import MAX_GAP_M
from .probe_held_fifth_axis_reserve import AXIS, guard, measured_feedback


class HeldFifthAxisReserveTests(unittest.TestCase):
    def test_near_limit_inward_and_outward_are_distinct(self):
        low,high = np.r_[np.full(6,-2.1642),0.,0.], np.r_[np.full(6,2.1642),[MAX_GAP_M/2.]*2]
        q = np.zeros(8)
        q[AXIS] = high[AXIS]-.021
        inward,outward = q.copy(),q.copy()
        inward[AXIS] -= .006
        outward[AXIS] += .006
        record = lambda end:SimpleNamespace(samples=np.stack((q,end)),segments=[{}])
        approved = guard(q,record(inward),(low,high))
        refused = guard(q,record(outward),(low,high))
        self.assertTrue(approved["admitted"] and approved["requested_inward"])
        self.assertFalse(refused["admitted"])

    def test_no_non_roundoff_or_arm_feedback_is_clipped(self):
        lo = np.r_[np.full(6,-3.),0.,0.]
        hi = np.r_[np.full(6,3.),[MAX_GAP_M/2.]*2]
        q = hi.copy()
        q[-1] += 5.e-9
        self.assertEqual(measured_feedback(q,lo,hi)[-1],hi[-1])
        q[-1] += 5.e-6
        self.assertIs(measured_feedback(q,lo,hi),q)
        q[AXIS] += 1.e-12
        self.assertIs(measured_feedback(q,lo,hi),q)
