from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from . import orchard_fragment_contact_learning as model
from . import orchard_fragment_geometry as geometry
from . import orchard_native_radius_contrast as contrast
from . import sealed_hash_session as sealed


class FragmentContactTests(unittest.TestCase):
    @staticmethod
    def candidate(trim, center):
        return dict(trim_m=trim, features=dict(surface_mm=center))

    def test_grid_uses_only_common_early_optical_support(self):
        c = self.candidate(-.00004, .1)
        too_far = self.candidate(.00044, -.371)
        edge = self.candidate(.00042, -.359)
        picks = [(.00044, [[c, edge], [c, too_far]]), (.00042, [[c, edge], [c, edge]])]
        self.assertEqual(contrast.choose_grid(picks), .00042)
        self.assertFalse(contrast.supported([c, self.candidate(.00042, float("nan"))]))

    def test_no_edge_permission_without_original_non_null_rank(self):
        menu = [-.00004, .00042]
        row = dict(action_protocol=contrast.SCHEMA, radius_mm=1.65, assigned_action=1, assigned_trim_m=menu[1])
        c = [self.candidate(trim, -.1) for trim in menu]
        for normal, want in ((None, None), (0, 1)):
            fake = lambda *_: lambda *_: (c, normal)
            rank = contrast.assigned_rank(fake)(None, None)
            self.assertEqual(rank(dict(case=row), None, None, None, None, None)[1], want)

    def test_consensus_can_reject_strips_but_requires_supported_length(self):
        x = np.linspace(-.027, .013, 9)
        points = np.column_stack((x, x*.16 + .0007, x*.08 + .071))
        points[[0, 2], 2] += .009
        fitted = geometry.robust_axis(points)
        self.assertIsNotNone(fitted)
        np.testing.assert_allclose(fitted[:, 1], fitted[:, 0]*.16 + .0007, atol=1e-9)
        self.assertIsNone(geometry.robust_axis(points[:3]))
        self.assertIsNone(geometry.robust_axis(points * .10))

    def test_zero_residual_declares_the_physical_geometric_interval(self):
        head = nn.Linear(3, 3)
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
        center, half = torch.tensor([.45, .45]), torch.tensor([.30, .65])
        estimate, bounds, p, shrink = model.net_scores(head, torch.zeros(2, 3), center, half, .08)
        torch.testing.assert_close(center, estimate)
        torch.testing.assert_close(half, bounds)
        self.assertTrue(torch.equal(shrink, torch.zeros(2)))
        self.assertLess(float(p[0]), .08)
        self.assertGreater(float(p[1]), .95)

    def test_abstentions_survive_the_physical_denominator(self):
        mode = model.PAIRED
        r = [dict(tree=1, contact=True, scores={mode: [.8, .8]}), dict(tree=2, contact=False, scores={mode: None})]
        actual = model.summarise(r, (mode,))[mode]
        self.assertEqual((actual["eligible"], actual["scored"], actual["trees"]), (2, 1, 1))
        self.assertAlmostEqual(actual["brier"], .04)

    def test_hash_session_does_not_reuse_an_input_after_atomic_replacement(self):
        a = sealed.approach_capture
        with TemporaryDirectory() as directory:
            path = Path(directory) / "fixed"
            path.write_bytes(b"first")
            with patch.object(a, "file_hash", wraps=a.file_hash) as sha, sealed.sealed_hash_session():
                original = a.fingerprints([path])
                a.require_hashes(original)
                self.assertEqual(sha.call_count, 1)
                different = path.with_suffix(".new")
                different.write_bytes(b"other")
                different.replace(path)
                with self.assertRaises(ValueError):
                    a.require_hashes(original)
                self.assertEqual(sha.call_count, 2)
