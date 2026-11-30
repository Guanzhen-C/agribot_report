import unittest

import numpy as np

from .orchard_confirmation_progress import check_arm


class ConfirmationProgressTests(unittest.TestCase):
    def receipt(self, intersection):
        station = dict(base=[0, 0, 0, 0, 0, 0, 1], park="locked", bases=[None]*5)
        axes = [[0., 0., 1.], [1., 0., 0.]]
        checks = [dict(valid=[0, 1]) for _ in range(3)] + [dict(valid=intersection)]
        nominal = dict(tree=13, site="fruit", stations=[station],
                       selected=dict(station=station, actions=[dict(approach_direction_in_base=a) for a in axes]))
        return station, dict(whole_nominal=nominal, nominal_world_directions=axes, arrival_rechecks=checks,
                             common_direction_ids=intersection)

    def test_requires_same_directions_in_all_profiles(self):
        for common, ready in (([0, 1], True), ([1], False)):
            with self.subTest(common=common):
                station, proof = self.receipt(common)
                result = check_arm(proof, 13, "fruit", station)
                self.assertTrue(result["nominal_arm_pair"])
                self.assertEqual(result["robust_arm_pair"], ready)

    def test_checks_original_station_direction_and_reported_intersection(self):
        station, proof = self.receipt([1])
        with self.assertRaisesRegex(ValueError, "original target"):
            check_arm(proof, 13, "other fruit", station)
        proof["nominal_world_directions"] = np.flip(proof["nominal_world_directions"], axis=0).tolist()
        with self.assertRaisesRegex(ValueError, "exact nominal"):
            check_arm(proof, 13, "fruit", station)
        station, proof = self.receipt([1])
        proof["common_direction_ids"] = [0, 1]
        with self.assertRaisesRegex(ValueError, "common directions"):
            check_arm(proof, 13, "fruit", station)

    def test_rejects_incomplete_residual_receipt(self):
        station, proof = self.receipt([0, 1])
        proof["arrival_rechecks"].pop()
        with self.assertRaisesRegex(ValueError, "Wrong number"):
            check_arm(proof, 13, "fruit", station)
