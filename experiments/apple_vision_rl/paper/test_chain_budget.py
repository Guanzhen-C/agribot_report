from itertools import permutations
import unittest

import numpy as np
import torch

from .chain_benchmark import follow_order, mean_and_ci, uniform_expectation
from .chain_train import listwise_loss, station_choices


class ChainBudgetTest(unittest.TestCase):
    def test_listwise_objective_promotes_one_complete_candidate(self):
        labels = torch.tensor([[1, 0, -1, -1], [1, 1, 1, 1], [1, 1, 1, 1], [0, -1, -1, -1]])
        groups = station_choices(["a", "a", "b", "c"], labels.numpy())
        self.assertEqual(groups.tolist(), [[0, 1]])
        scores = torch.tensor([-1.0, -1.0, -1.0, -1.0], requires_grad=True)
        loss = listwise_loss(scores, labels, groups)
        self.assertAlmostEqual(float(loss.detach()), np.log(2.), places=5)
        loss.backward()
        self.assertGreater(scores.grad[0], 0.)
        self.assertLess(scores.grad[1], 0.)
        self.assertEqual(scores.grad[2:].tolist(), [0., 0.])

    def test_uniform_matches_exhaustive_orderings_and_actual_stop(self):
        angles = [(0., 0.), (0., -.2), (.3, -.2)]
        trace = {v: dict(labels=([1]*4 if i == 1 else [1, 0, None, None]), planning_calls=3+i, wall_sec=.4+i)
                 for i, v in enumerate(angles)}
        self.assertFalse(follow_order(angles, trace, 1)["planned"])
        for budget in range(1, 4):
            trials = [follow_order(order, trace, budget) for order in permutations(angles)]
            analytic = uniform_expectation(angles, trace, budget)
            for key, average in analytic.items():
                self.assertAlmostEqual(average, np.mean([t[key] for t in trials]), places=8)

    def test_continuous_reference_retains_fractional_proportion(self):
        result = mean_and_ci([True, False, True], [.5, .5, 0.], [11, 11, 13], seed=4)
        self.assertEqual(result["trees"], 2)
        self.assertAlmostEqual(result["delta"], 1./3.)


if __name__ == "__main__":
    unittest.main()
