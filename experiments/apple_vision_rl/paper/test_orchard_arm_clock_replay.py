import unittest

from .orchard_arm_clock_replay import interval_stats
from .orchard_clock_replay import clock_summary


class ArmClockTest(unittest.TestCase):
    def test_native_clocks_can_be_verified_at_separate_rates(self):
        for interval, expected in ((10, (8, 12, 36)), (20, (17, 24, 49)), (100, (90, 110, 245))):
            stamps = [i*interval*1_000_000 for i in range(1, 31)]
            case = interval_stats(stamps, *(r*1_000_000 for r in expected))
            self.assertEqual(case["median_ns"], interval*1_000_000)

    def test_old_clock_cannot_pass_the_high_rate_check(self):
        with self.assertRaises(ValueError):
            clock_summary([i*100_000_000 for i in range(50)])
        with self.assertRaises(ValueError):
            interval_stats([1, 2, 2], 1, 2, 3)


if __name__ == "__main__":
    unittest.main()
