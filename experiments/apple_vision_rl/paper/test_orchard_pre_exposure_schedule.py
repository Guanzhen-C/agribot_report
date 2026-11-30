"""The schedule can only narrow the existing predicted time and collision gate."""

import math
import unittest

from .orchard_pre_exposure_schedule import PREVIEW_MARGIN_S, remaining, screened_choice


def offer(i,score,duration,*,kind="switch",ok=True):
    return dict(index=i,kind=kind,score=score,certified=ok,remaining_s=duration)


class CheckedSequenceTests(unittest.TestCase):
    def test_archived_top_choice_cannot_start_exposure(self):
        old=remaining(1.105678692,2.577573566,2.021671236)
        self.assertAlmostEqual(old,10.804923494,places=8)
        self.assertIsNone(screened_choice([offer(5,1.1,old)]))

    def test_selects_best_scored_certified_direction_that_fits(self):
        rows=[offer(5,1.2,10.1),offer(1,1.,8.3),offer(2,1.1,9.6),offer(3,1.4,8.1,ok=False)]
        self.assertEqual(screened_choice(rows),rows[2])

    def test_same_geometric_action_prefers_shorter_move(self):
        a=offer(2,.7,8.5)
        b=offer(2,.7,8.1,kind="continue")
        self.assertEqual(screened_choice([a,b]),b)

    def test_no_relaxation_near_ten_seconds(self):
        self.assertIsNone(screened_choice([offer(2,1.,10.-PREVIEW_MARGIN_S+1e-6)]))
        self.assertIsNotNone(screened_choice([offer(2,1.,10.-PREVIEW_MARGIN_S-1e-6)]))

    def test_nonfinite_or_negative_work_rejected(self):
        self.assertIsNone(screened_choice([offer(0,math.nan,8.0)]))
        with self.assertRaises(ValueError):
            remaining(1.,-.01,1.)
