import unittest

from ..build_early_overview_contacts import output_mark, pair_candidates, STOCK_FOV, WIDE_FOV
from .original_overview_survey import contact_feedback


class OriginalOverviewTest(unittest.TestCase):
    def test_contact_uses_recent_causal_feedback_only(self):
        rows = {
            800_000_000: dict(feedback_ns=798_000_000, measured=[0., 0., 0.]),
            905_000_000: dict(feedback_ns=892_000_000, measured=[1., 2., 3.]),
            998_000_000: dict(feedback_ns=920_000_000, measured=[4., 5., 6.]),
            999_000_000: dict(feedback_ns=1_000_000_000, measured=[4., 5., 6.]),
            1_001_000_000: dict(feedback_ns=1_001_000_000, measured=[7., 8., 9.]),
        }
        self.assertEqual(contact_feedback(rows, 1_000_000_000),
                         (892_000_000, 905_000_000, [1., 2., 3.]))

    def test_contact_does_not_invent_missing_measurements(self):
        self.assertIsNone(contact_feedback({1: dict(feedback_ns=1, measured=[float("nan"), 0., 0.])}, 1))
        self.assertIsNone(contact_feedback({}, 1))

    def test_calibrated_center_and_edges(self):
        self.assertEqual(output_mark([128.,128.], WIDE_FOV), [128.,128.])
        mapped = output_mark([128.,128.], STOCK_FOV)
        self.assertAlmostEqual(mapped[0], 128., delta=.5)
        self.assertAlmostEqual(mapped[1], 128., delta=.5)
        self.assertGreater(output_mark([0.,32.], STOCK_FOV)[0], 0.)
        self.assertLess(output_mark([256.,224.], STOCK_FOV)[1], 224.)
        with self.assertRaises(ValueError):
            output_mark([128.,128.], 1.)

    def test_early_sampling_does_not_leak_contact_frame(self):
        rows = [dict(time_ns=t) for t in (1_500_000_000, 20, 20, 100_000_000, 1_000_000_000)]
        observed = [r["time_ns"] for r in pair_candidates(rows, 1_620_000_000)]
        self.assertEqual(observed, [20, 1_000_000_000])


if __name__ == "__main__":
    unittest.main()
