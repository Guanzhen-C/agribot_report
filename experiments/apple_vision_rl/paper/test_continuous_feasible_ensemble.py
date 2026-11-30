from types import SimpleNamespace
import unittest

import numpy as np

from ..continuous_chunk import HORIZON
from .continuous_feasible_ensemble import select


class VLASampleSelectionTest(unittest.TestCase):
    def test_rejects_kinematic_and_native_collision_before_selecting_stock_output(self):
        candidates = np.zeros((3, HORIZON, 7))
        candidates[:, :, 0] = np.array([.006, .007, .008])[:, None]
        checked = []

        def verify(actions, native_collision):
            offset = round(float(actions[0, 0]), 3)
            checked.append((offset, native_collision))
            if offset == .006:
                raise ValueError("stock time limit")
            if native_collision and offset == .007:
                raise ValueError("stock collision")
            return SimpleNamespace(segments=[{}])

        winner, report = select(candidates, verify)
        self.assertEqual(winner, 2)
        self.assertEqual(report["collision"][0]["rejected"], "stock collision")
        self.assertTrue(any(n for _, n in checked))

    def test_no_safe_native_candidates_means_no_motion(self):
        def verify(actions, native_collision):
            if native_collision:
                raise ValueError("not collision free")
            return SimpleNamespace(segments=[{}])

        winner, report = select(np.zeros((2, HORIZON, 7)), verify)
        self.assertIsNone(winner)
        self.assertEqual(len(report["collision"]), 2)


if __name__ == "__main__":
    unittest.main()
