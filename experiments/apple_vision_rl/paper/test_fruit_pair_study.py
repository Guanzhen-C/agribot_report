import unittest

import torch

from .fruit_pair_study import intervention_loss, paired_delta


class FruitPairStudyTest(unittest.TestCase):
    def test_intervention_rewards_selective_change_not_scene_wide_change(self):
        images = torch.zeros((1, 5, 9, 9))
        y = torch.zeros((1, 1, 9, 9))
        y[:, :, 4, 4] = 1.
        selective = torch.cat([1.5*y, torch.zeros_like(y)])
        broad = torch.cat([1.5*torch.ones_like(y), torch.zeros_like(y)])
        self.assertEqual(intervention_loss(selective, images, images, y).item(), 0.)
        self.assertGreater(intervention_loss(broad, images, images, y).item(), 0.)
        self.assertGreater(intervention_loss(-selective, images, images, y).item(), 0.)

    def test_tree_resampling_does_not_count_repeated_poses_as_trees(self):
        control = dict(mode="shuffled", records=[dict(tree=5, tp=8, fp=1, fn=1, seen_neighbours=[])]*2)
        other = dict(mode="matched", records=[dict(tree=5, tp=9, fp=0, fn=1, seen_neighbours=[])]*2)
        comparison = paired_delta([control, other], "shuffled", "matched", samples=15)
        self.assertEqual(comparison["trees"], 1)
        for bound in comparison["estimated_interval"]:
            self.assertAlmostEqual(bound, .1)
