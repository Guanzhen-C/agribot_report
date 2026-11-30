"""Ensure the planned views increase angular coverage without relabeling old captures."""

from collections import Counter
import unittest

from .capture_diverse_panorama_parks import cell, diversity


class DiverseParkTests(unittest.TestCase):
    def test_reused_or_nearly_identical_rays_are_not_selected(self):
        old = [(None,[0,0,0],[60,40])]
        narrow = ((.07,0,.12),[0,0,0],[61,43])
        self.assertIsNone(diversity([narrow],Counter(),old))

    def test_new_bins_rank_ahead_of_often_sampled_bins(self):
        common = ((.07,0,.12),[0,0,0],[100,110])
        rare = ((.07,0,-.12),[0,0,0],[190,220])
        known = Counter({cell(common[-1]):4})
        self.assertEqual(diversity([common,rare],known,[]),rare)


if __name__ == "__main__":
    unittest.main()
