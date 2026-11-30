"""Duplicated native exposures cannot inflate the new visual-action evidence."""

import unittest

from .assemble_unique_native_action_pairs import unique


class UniqueActionPairTests(unittest.TestCase):
    def test_same_nominal_frame_cannot_pair_twice(self):
        common = dict(tree=21,source_times_ns=[100,200])
        rows = [common|dict(source_tapes=["one","two"],displacement_difference_mm=14),
                common|dict(source_tapes=["one","three"],displacement_difference_mm=24),
                common|dict(source_tapes=["four","five"],displacement_difference_mm=16)]
        self.assertEqual(unique(rows),[1,2])


if __name__ == "__main__":
    unittest.main()
