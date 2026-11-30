import unittest

import numpy as np
import torch

from .body_study import consistency, support_weights
from .chain_features import FEATURE_SIZE
from .chain_sweep import APPROACH_SIZE, SWEEP_SIZE
from .feedback_q import CHECK_COST, DISCOUNT, levels_for, q_targets, rollout


class BodyPairTest(unittest.TestCase):
    def test_support_adjustment_uses_affected_part_of_the_path(self):
        visible = torch.zeros(1, 1, SWEEP_SIZE)
        changed = visible.clone()
        changed[..., FEATURE_SIZE:FEATURE_SIZE+APPROACH_SIZE] = 1.
        weight = support_weights(visible, changed)[0, 0]
        self.assertLess(weight[0], .01)
        self.assertEqual(weight[1:3].tolist(), [1., 1.])

    def test_agreement_does_not_train_unattempted_stages(self):
        a = torch.ones(1, 1, 4, requires_grad=True)
        b = torch.zeros_like(a)
        labels = torch.tensor([[[[1, 0, -1, -1]]]])
        loss = consistency(a, b, torch.ones_like(a), labels)
        loss.backward()
        self.assertGreater(a.grad[0, 0, 0], 0)
        self.assertEqual(a.grad[0, 0, 2:].tolist(), [0., 0.])


class FeedbackQTest(unittest.TestCase):
    def test_failure_is_the_only_observation_on_transition(self):
        levels = levels_for(np.array([[[0, 2, -1]]]))
        _, before, links, reward = levels[3]
        self.assertEqual(before.tolist(), [[-1, -1, -1]])
        after = levels[2][1]
        self.assertEqual(after[links[0, 0]].tolist(), [0, -1, -1])
        self.assertEqual(after[links[0, 1]].tolist(), [-1, 2, -1])
        self.assertEqual(links[0, 2], -1)
        value = q_targets(reward, links, torch.full((len(after),), .5))
        self.assertAlmostEqual(float(value[0, 0]), .5*DISCOUNT-CHECK_COST)
        self.assertAlmostEqual(float(value[0, 2]), 1.-CHECK_COST)

    def test_rollout_never_repeats_failed_candidate_and_stops_on_success(self):
        args = []

        def predict(_: np.ndarray, history, remaining):
            args.append((history.tolist(), remaining))
            return np.array([3., 2., 1.])

        stops = np.array([[1, 1, 0, -1], [1, 1, 1, 1], [0, -1, -1, -1]])
        result = rollout(np.zeros((3, 1)), stops, [.1, .2, .4], predict)
        self.assertTrue(result["success"])
        self.assertEqual([e["index"] for e in result["attempts"]], [0, 1])
        self.assertEqual(args, [([-1, -1, -1], 3), ([2, -1, -1], 2)])
