from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from .chain_features import FEATURE_SIZE
from .chain_learning import Scorer
from .chain_sweep import APPROACH_SIZE, CHANNELS, SCHEMA, SWEEP_SIZE, SweepView
from .chain_train import SweepModel


class ChainSweepTest(unittest.TestCase):
    def test_only_measured_clear_rays_are_free(self):
        depth = np.full((48, 64), .5)
        depth[24, 16] = np.nan
        image = np.zeros((48, 64, 3), dtype=np.uint8)
        view = SweepView(image, depth, [0, 0, 0, 0, 0, 0, 1], 1.1, [.532, 0, 0], [])
        support = view.ray_support(np.array([[.4, 0, 0], [.5, 0, 0], [.6, 0, 0], [.4, 1, 0],
                                              [-.5, 0, 0], [.4, .4*16/view.focal, 0]]))
        np.testing.assert_array_equal(support, [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0],
                                                [0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1]])
        image[24, 32, 0] = 200
        # A red target surface is not a branch, but space behind it is still not certified free.
        np.testing.assert_array_equal(view.ray_support(np.array([[.5, 0, 0], [.6, 0, 0]])), [[0, 0, 1, 0]]*2)

    def test_profiles_encode_asymmetric_paths_and_keep_the_old_features(self):
        depth = np.full((120, 160), .39)
        image = np.zeros((*depth.shape, 3), dtype=np.uint8)
        view = SweepView(image, depth, [0, 0, 0, 0, 0, 0, 1], 1.1, [.45, 0, 0], [[.39, 0., .05]])
        prefix = np.arange(FEATURE_SIZE, dtype=np.float32)
        first = view.features(prefix, [0, 0, 0], [0, 0, 1], 0, 0)
        other = view.features(prefix, [0, 0, 0], [0, 0, 1], np.pi, 0)
        np.testing.assert_array_equal(first[:FEATURE_SIZE], prefix)
        self.assertEqual(first.shape, (SWEEP_SIZE,))
        free = lambda x: x[FEATURE_SIZE:FEATURE_SIZE+APPROACH_SIZE].reshape(-1, CHANNELS)[:, 2].mean()
        self.assertGreater(free(first), free(other))
        for row in (first, other):
            rays = row[FEATURE_SIZE:].reshape(-1, CHANNELS)[:, 1:]
            np.testing.assert_allclose(rays.sum(axis=1), 1., atol=1e-6)

    def test_exported_sweep_logits_match_training_network(self):
        torch.manual_seed(7)
        model = SweepModel()
        with torch.no_grad():
            model.approach_residual.weight.normal_(std=.09)
            model.loaded_residual.weight.normal_(std=.14)
        features = torch.randn((11, SWEEP_SIZE))
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / "model.npz"
            np.savez(weights, schema=SCHEMA, method="budget", angles=[[0., -.2]],
                     **{name: value.detach().numpy() for name, value in model.state_dict().items()})
            scorer = Scorer(weights)
            self.assertTrue(scorer.sweep)
            np.testing.assert_allclose(scorer.logits(features.numpy()), model(features).detach().numpy(), atol=1e-6)
            self.assertEqual(scorer.score(np.empty((0, SWEEP_SIZE))).shape, (0,))


if __name__ == "__main__":
    unittest.main()
