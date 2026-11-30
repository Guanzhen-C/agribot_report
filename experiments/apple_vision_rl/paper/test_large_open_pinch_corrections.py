import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .collect_large_open_pinch_corrections import alternatives, pinch_error


class TestLargeOpenPinch(unittest.TestCase):
    def test_symmetric_jaw_axes_and_orthogonal_rotation(self):
        source = Rotation.identity()
        for angle,expected in ((0.,0.),(89.,89.),(-89.,89.),(180.,0.)):
            self.assertAlmostEqual(pinch_error(Rotation.from_euler("z",angle,degrees=True),source),expected)

    def test_ik_solution_must_match_real_requested_pose(self):
        class FalseIK:
            lower = np.full(6,-7.)
            upper = np.full(6,7.)

            def pose(self,q):
                return np.zeros(3),Rotation.identity()

            def solve(self,*_):
                return np.zeros(6)

        self.assertEqual(alternatives(FalseIK(),np.zeros(6),1),[])
