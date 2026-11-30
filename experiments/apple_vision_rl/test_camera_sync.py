import unittest

from camera_sync import closest_frame, fresh_pair


class CameraSyncTest(unittest.TestCase):
    def test_out_of_order_delivery_can_use_a_buffered_fresh_pair(self):
        rgb = [(40, "matching"), (90, "latest")]
        depth = [(43, "depth")]
        self.assertEqual(fresh_pair(rgb, depth, 36, max_skew=5), ("matching", "depth", 43))

    def test_pre_motion_frames_and_over_skew_pairs_stay_rejected(self):
        self.assertIsNone(fresh_pair([(40, "rgb")], [(43, "depth")], 40, max_skew=5))
        self.assertIsNone(fresh_pair([(51, "rgb")], [(43, "depth")], 40, max_skew=5))

    def test_triple_view_requires_an_overview_match_for_the_selected_depth(self):
        rgb = [(40, "old_r"), (81, "new_r")]
        depth = [(81, "new_d"), (41, "old_d")]
        overview = [(42, "overview")]
        self.assertEqual(fresh_pair(rgb, depth, 30, max_skew=5,
                         match_depth=lambda t: closest_frame(overview, t, 8) is not None), ("old_r", "old_d", 41))
