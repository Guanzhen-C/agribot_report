from collections import Counter
import math
import unittest
from unittest.mock import patch

import numpy as np

from . import orchard_native_observation_value as native
from . import orchard_observation_development_bank as capture
from . import orchard_observation_value as value


class ObservationValueTest(unittest.TestCase):
    def test_static_target_uses_only_the_known_pose_and_declared_displacement(self):
        q = [0., 0., math.sqrt(.5), math.sqrt(.5)]
        first = dict(tcp=[1., 2., 3., *q])
        np.testing.assert_allclose(value.pose_before_short(first, .002, .25),
                                   [.99775, 2., 3.+value.PREGRASP_DISTANCE, *q], atol=1e-9)

    def test_motion_and_both_remaining_budgets_are_independent_vetoes(self):
        self.assertTrue(value.eligible(2., 3., 2., 3., True))
        self.assertFalse(value.eligible(2., 2.99, 2., 3., True))
        self.assertFalse(value.eligible(1.99, 3., 2., 3., True))
        self.assertFalse(value.eligible(2., 3., 2., 3., False))
        self.assertFalse(value.eligible(math.nan, 3., 2., 3., True))

    def test_unavailable_geometry_cannot_bypass_the_path_gate(self):
        d = dict(available={value.ROBUST: None})
        bundle = dict(calibration={}, constant=1.)
        self.assertFalse(value.select("short_only", d, bundle, True, 1.0)["request"])
        self.assertTrue(value.select("always_long", d, bundle, True, 1.0)["request"])
        self.assertFalse(value.select("always_long", d, bundle, False, 1.0)["request"])
        self.assertIsNone(value.select("short_only", d, bundle, True, 1.0)["score"])

    def test_training_loss_values_contact_more_than_label_agreement(self):
        self.assertEqual(4, value.loss(.99, False) - value.loss(.01, False))
        self.assertEqual(-1, value.loss(.99, True) - value.loss(None, True))
        self.assertEqual(0, value.loss(None, False))

    def test_runtime_refreshes_budget_after_reading_the_two_original_images(self):
        budget = dict(sim_room_s=3., wall_room_s=2., sim_extra_s=1.5, wall_extra_s=2.1, route_checked=True)
        history = []
        views = [dict(path="far"), dict(path="short")]

        def indicate(_p, seen, _goal, _base, _optics, _fitted):
            self.assertEqual(views, seen)
            history.append("read")
            return [], None

        def new_clock():
            history.append("clock")
            return budget

        with patch.object(native.LIVE, "rank", indicate):
            result = native.choose(dict(observer="always_long"), None, None, dict(calibration={}, constant=0.),
                                   *views, [], [], measure=new_clock)
        self.assertEqual(["read", "clock"], history)
        self.assertFalse(result["inspect"]["request"])
        self.assertEqual(["far", "short"], result["frames"])

    def test_development_width_cross_retains_both_view_and_offset_signs(self):
        for park in capture.STATIONS:
            for radius in capture.RADII_MM:
                request = capture.probes(park, radius)
                self.assertEqual(request, capture.probes(park, radius))
                self.assertEqual(list(range(8)), [r["index"] for r in request])
                counts = Counter((r["short_m"], r["lateral_mm"] > 0) for r in request)
                self.assertEqual({(m, sign): 2 for m in capture.SHORT_M for sign in (True, False)}, counts)
