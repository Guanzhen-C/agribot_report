import unittest

import torch

from . import orchard_contact_envelope as envelope
from . import orchard_dense_contact_edges as dense


class ContactEnvelopeTests(unittest.TestCase):
    def test_boundary_schedule_is_reproducible_and_signed(self):
        first = dense.schedule(53004)
        self.assertEqual(first, dense.schedule(53004))
        self.assertEqual(sorted(x["lateral_mm"] for x in first), list(dense.OFFSETS_MM))
        self.assertEqual([x["index"] for x in first], list(range(9)))

    def test_asymmetric_probability_is_sensitive_to_sign(self):
        offsets = torch.tensor([-.49, .49])
        bounds = torch.tensor([-.37, .62])
        q = envelope.geometry(.08, offsets, bounds, .04)
        self.assertLess(float(q[0]), .2)
        self.assertGreater(float(q[1]), .8)
        reflected = envelope.geometry(.08, -offsets, -bounds.flip(0), .04)
        self.assertTrue(torch.allclose(q, reflected))

    def test_folds_group_both_views_and_reject_prior_overlap(self):
        old = [dict(tree=1, key="old")]
        new = [dict(tree=t, key=f"{t}:{i}", views=[{}, {}]) for t in (2, 3, 4) for i in range(2)]
        for held, train, test in envelope.folds(old, new):
            self.assertNotIn(held, {r["tree"] for r in train})
            self.assertEqual({r["tree"] for r in test}, {held})
            self.assertEqual(len(test), 2)
            self.assertEqual(len(train), 5)
        with self.assertRaises(ValueError):
            list(envelope.folds(old + new[:1], new))

    def test_evidence_count_and_nonmonotonic_bracket(self):
        scores = [{k: p for k in envelope.METHODS} for p in (.4, .8)]
        result = envelope.held_metrics([dict(contact=True, scores=scores)])
        self.assertEqual(result["probes"], 1)
        self.assertAlmostEqual(result["methods"][envelope.GLOBAL]["brier"], .2)
        brackets = envelope.measured_brackets([
            dict(tree=2, actual_mm=x, bilateral=hit) for x, hit in ((-.4, True), (-.6, False), (.45, False), (.55, True))])
        self.assertEqual(brackets['2']["negative"]["nearest_partial_mm"], .6)
        self.assertFalse(brackets['2']["negative"]["nonmonotonic"])
        self.assertTrue(brackets['2']["positive"]["nonmonotonic"])
