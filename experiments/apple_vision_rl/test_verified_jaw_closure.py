import unittest

import numpy as np

from .continuous_chunk import HORIZON
from .project_verified_jaw_closure import symmetric_closure


def raw():
    commands = np.zeros((HORIZON,8))
    commands[:,:6] = np.arange(HORIZON)[:,None]*.001
    commands[:,6] = np.maximum(.0014,.0088-np.arange(HORIZON)*.00115)
    commands[:,7] = np.maximum(.0014,.0086-np.arange(HORIZON)*.00112)
    return commands


class JawClosureProjectionTest(unittest.TestCase):
    def test_preserves_six_arm_channels_and_total_jaw_width_exactly(self):
        commands = raw()
        projected = symmetric_closure(commands,.0178)
        np.testing.assert_array_equal(projected[:,:6],commands[:,:6])
        np.testing.assert_array_equal(projected[:,6],projected[:,7])
        np.testing.assert_array_equal(projected[:,6:].sum(1),commands[:,6:].sum(1))

    def test_does_not_admit_a_reopening_or_large_finger_asymmetry(self):
        commands = raw()
        for tick,value in ((10,.0025),(5,.006)):
            invalid = commands.copy()
            invalid[tick,6] = value
            with self.assertRaises(ValueError):
                symmetric_closure(invalid,.0178)

    def test_does_not_count_substantial_motion_after_dispatch_prefix(self):
        commands = raw()
        commands[:4,6:] = .0087
        with self.assertRaises(ValueError):
            symmetric_closure(commands,.0178)
