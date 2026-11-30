import unittest

import torch

from . import orchard_confirm_selective_contacts as confirmation
from . import orchard_radius_confirmation_bank as bank
from . import orchard_selective_contact_calibration as calibration


class SelectiveCalibrationTest(unittest.TestCase):
    def test_uncertainty_distinguishes_support_loss_and_shape_ambiguity(self):
        physics = {"bias_mm": 0., "width_mm": .08}
        measured = {"center_mm": .50, "radius_mm": 2., "loss": .01}
        ambiguous = {"center_mm": .50, "radius_mm": 1.4, "loss": .0105}

        def gate(axes, candidates):
            return calibration.uncertainty(dict(full_axes=axes, profile=candidates), physics, 0.)

        self.assertLess(gate(2, [measured]), .03)
        self.assertEqual(gate(1, [measured]), .5)
        self.assertGreater(gate(2, [measured, ambiguous]), .9)

    def test_zero_gate_preserves_geometric_interval_exactly(self):
        head = calibration.predictor(calibration.GLOBAL, 3)
        with torch.no_grad():
            head.offset.copy_(torch.tensor([10., -10., 10.]))
        x = torch.ones(1, 2, 3)
        center, half = torch.tensor([[.22, -.30]]), torch.tensor([[.35, .65]])
        u, extent, proposed, _ = calibration.bounded(head, x, center, half, .09, torch.zeros(1, 2))
        self.assertTrue(torch.equal(center, u))
        self.assertTrue(torch.equal(half, extent))
        self.assertTrue(torch.equal(proposed, calibration.model.risk.interval_probability(center, .09, -half, half)))
        changed, new_half, _, _ = calibration.bounded(head, x, center, half, .09, torch.ones(1, 2))
        torch.testing.assert_close(changed - center, torch.full_like(center, .18))
        torch.testing.assert_close(new_half - half, torch.full_like(half, -.12))

    def test_each_tree_has_the_same_cross_and_salted_order(self):
        jobs = []
        for tag in bank.STATIONS:
            station = dict(tree=int(tag[1:6]), id=tag)
            first = bank.assignments(station)
            self.assertEqual(first, bank.assignments(station))
            self.assertEqual(set(bank.RADII_MM), {r["radius_mm"] for r in first})
            for row in first:
                self.assertEqual(set(bank.OFFSETS_MM), {x["lateral_mm"] for x in row["probes"]})
            jobs.extend(first)
        self.assertEqual(24, len(confirmation.membership({"jobs": jobs})))
        with self.assertRaisesRegex(ValueError, "only once"):
            confirmation.membership({"jobs": [*jobs, jobs[0]]})

    def test_primary_uses_one_weight_per_tree_and_same_closures(self):
        a, b = (bank.PRIMARY[k] for k in ("treatment", "control"))
        positive = dict(tree=1, contact=True, scores={a: [.8, .8], b: [.2, .2]})
        negative = dict(tree=2, contact=False, scores={a: [.4, .4], b: [.1, .1]})
        absent = dict(tree=3, contact=True, scores={a: [.2, .9], b: None})
        result = confirmation.primary_endpoint([positive] * 4 + [negative, absent], [1, 2, 3])
        self.assertEqual(5, result["scored"])
        self.assertFalse(result["all_trees_scored"])
        self.assertIsNone(result["delta_by_tree"]["3"])
        self.assertAlmostEqual(-.225, result["delta_brier"])

    def test_veto_stays_in_enrollment_without_a_fabricated_contact(self):
        veto = dict(tree=2, station="station", index=0, status="motion_not_issued")
        (row,) = confirmation.score_attempts([veto], {}, {("station", 0): (2, 1.6, .42)}, None, None, None, None)
        self.assertNotIn("contact", row)
        self.assertEqual("motion_not_issued", row["status"])
        self.assertTrue(all(x is None for x in row["scores"].values()))
