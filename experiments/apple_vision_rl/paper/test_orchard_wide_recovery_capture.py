import unittest

import numpy as np

from .orchard_wide_recovery_capture import contact_time, select_frontier


class WideRecoveryCaptureTest(unittest.TestCase):
    def test_reports_earliest_body_or_branch_contact_not_witnessed_stem_contact(self):
        finger = "hil_ackermann::manipulator_finger1::finger_pad"
        rows = [
            dict(sim_s=1.1, contacts=[]),
            dict(sim_s=1.4, contacts=[[finger,"harvest_apple_2::fruit::grasp_stem",1]]),
            dict(sim_s=1.9, contacts=[[finger,"harvest_apple_2::fruit::fruit_body",2]]),
            dict(sim_s=2.1, contacts=[[finger,"orchard_geometry::branch_1",1]]),
        ]
        self.assertEqual(contact_time(rows), 1_900_000_000)
        self.assertIsNone(contact_time(rows[:2]))

    def test_precontact_packets_exclude_future_and_thin_repeated_poses(self):
        samples = [dict(stamp=i*300_000_000,tcp=np.array([.025*i,0.,0.])) for i in range(12)]
        seeds = select_frontier(samples, 2_590_000_000)
        self.assertEqual([r["stamp"] for r in seeds], [1_200_000_000,1_800_000_000,2_400_000_000])
        self.assertEqual(select_frontier(samples, 850_000_000), [])


if __name__ == "__main__":
    unittest.main()
