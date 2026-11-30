"""Keep future jaw forecasts separate from executed and measured aperture."""

import unittest

import numpy as np

from ..continuous_chunk import HORIZON,EXECUTE_STEPS
from .audit_empty_pinch_dispatch_distribution import counts_for


class ApertureCountsTests(unittest.TestCase):
    def test_prediction_does_not_become_measured_contact(self):
        bank = np.zeros((3,HORIZON,7),dtype=float)
        bank[:,:,6] = .017
        bank[0,EXECUTE_STEPS-1,6] = .005
        bank[1,EXECUTE_STEPS,6] = .005
        values,early,full = counts_for(bank,.016)
        self.assertEqual(early.tolist(),[True,False,False])
        self.assertEqual(full.tolist(),[True,True,False])
        self.assertEqual(values["measured_low"],0)
        self.assertEqual(values["only_late_low"],1)


if __name__ == "__main__":
    unittest.main()
