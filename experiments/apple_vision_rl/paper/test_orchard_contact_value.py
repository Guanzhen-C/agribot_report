import unittest

import numpy as np
import torch

from .orchard_contact_bank import OFFSETS_MM, schedule
from .orchard_contact_value import calibrate, infer, physical_probability, statistics, train
from .orchard_contact_value_evidence import paired
from .orchard_unsegmented_contact_value import surface


class ContactValueTests(unittest.TestCase):
    def test_fixed_signed_protocol(self):
        order = schedule(119)
        self.assertEqual(order, schedule(119))
        self.assertEqual([r["index"] for r in order], list(range(len(OFFSETS_MM))))
        self.assertEqual(sorted(r["lateral_mm"] for r in order), list(OFFSETS_MM))

    def test_contact_corridor_probability_is_symmetric(self):
        self.assertAlmostEqual(physical_probability(.7, .15), physical_probability(-.7, .15))
        self.assertGreater(physical_probability(.05, .15), physical_probability(.6, .15))
        analytic = physical_probability(.2, .15)
        differentiable = physical_probability(torch.tensor(.2), torch.tensor(.15))
        self.assertAlmostEqual(differentiable.item(), analytic, places=6)

    def test_unsupported_calibration_never_authorizes(self):
        rows = [dict(key="positive", tree=3, label="bilateral", measured_mm=.1),
                dict(key="negative", tree=3, label="partial", measured_mm=-.8)]
        pred = {"positive":dict(p=.98, center_mm=.1, scale_mm=.13)}
        gate = calibrate(rows, pred)
        self.assertIsNone(gate)
        result = statistics(rows, pred, gate)
        self.assertEqual(result["true_admissions"], 0)
        self.assertEqual(result["supported"], 1)
        pred["negative"] = dict(p=.7, center_mm=-.8, scale_mm=.4)
        result = statistics(rows, pred, calibrate(rows, pred))
        self.assertEqual(result["true_admissions"], 1)
        self.assertEqual(result["false_admissions"], 0)

    def test_lateral_head_learns_a_bounded_residual(self):
        rows = []
        for tree in (3, 4):
            for i, y in enumerate((-.92, -.35, .01, .48, .92)):
                label = "bilateral" if abs(y) < .50 else "partial"
                rows.append(dict(key=f"{tree}:{i}", tree=tree, label=label, measured_mm=y,
                                 features={"networks":{"single_view":{"x":[y, y*y], "prior_mm":y+.32}}}))
        self.assertIsNone(train(rows[:5], "single_view", 137))
        model = train(rows, "single_view", 137)
        prediction = infer(rows, "single_view", model)
        mae = sum(abs(r["measured_mm"]-prediction[r["key"]]["center_mm"]) for r in rows)/len(rows)
        self.assertLess(mae, .15)

    def test_only_common_scores_contribute_to_paired_error(self):
        r = dict(key="a", tree=3, bilateral=False, measured_mm=1.)
        unseen = dict(key="b", tree=4, bilateral=True, measured_mm=0., prediction=None)
        left = r | dict(prediction=dict(center_mm=.5, p=.6))
        right = r | dict(prediction=dict(center_mm=.9, p=.2))
        evidence = paired(dict(records=[left, unseen], supported=1), dict(records=[right, unseen], supported=1))
        self.assertEqual(evidence["common"], 1)
        self.assertAlmostEqual(evidence["delta"]["absolute_difference_mm"]["tree_mean"], -.4)
        with self.assertRaisesRegex(ValueError, "held-out tree"):
            paired(dict(records=[left], supported=1), dict(records=[right | {"tree":5}], supported=1))

    def test_unsegmented_depth_uses_the_transported_axis_without_a_mask(self):
        pts = np.array([[-.018,.0018,.071], [.005,0.,.071], [.005,.012,.071]])
        data = dict(xyz=pts, roi=np.array([True,True,True]))
        summary, support = surface(data, [[-.018,0.,.071], [.005,0.,.071]])
        self.assertEqual(len(summary), 15)
        self.assertEqual(support, 1)
