import unittest

import numpy as np
import torch
from torch.nn import functional as F

from .repeat_study import compare, outcomes, training_loss, validate_probes


class RepeatedPlanningTest(unittest.TestCase):
    def test_rounds_require_one_complete_angle_permutation(self):
        a, b = [0., -.2], [0., 0.]
        success, reject = [1, 1, 1, 1], [1, 0, None, None]
        probes = [dict(round=0, angle=b, order=0, labels=reject, wall_sec=.1),
                  dict(round=0, angle=a, order=1, labels=success, wall_sec=.4),
                  dict(round=1, angle=a, order=0, labels=reject, wall_sec=.2),
                  dict(round=1, angle=b, order=1, labels=success, wall_sec=.3)]
        labels, time = validate_probes(probes, [a, b], 2)
        np.testing.assert_array_equal(labels[:, :, 1], [[1, 0], [0, 1]])
        np.testing.assert_allclose(time, [[.4, .1], [.2, .3]])
        for invalid in (probes[:3], [*probes, probes[0]], [dict(probes[0], order=1), *probes[1:]]):
            with self.assertRaises(ValueError):
                validate_probes(invalid, [a, b], 2)

    def test_count_loss_matches_observed_only_binary_log_loss(self):
        values = torch.tensor([[[.3, -.1, .2, .7], [-.3, .5, -.8, 1.2]]], requires_grad=True)
        labels = torch.tensor([[[[1, 1, 1, 1], [1, 0, -1, -1]], [[1, 1, 0, -1], [0, -1, -1, -1]]]])
        expanded = values[:, None].expand_as(labels)
        expected = []
        for stage in range(4):
            mask = labels[..., stage] >= 0
            expected.append(F.binary_cross_entropy_with_logits(expanded[..., stage][mask], labels[..., stage][mask].float()))
        result = training_loss(values, labels, "repeat_chain")
        self.assertAlmostEqual(float(result), float(torch.stack(expected).mean()), places=6)
        result.backward()
        np.testing.assert_array_equal(values.grad[0, 1, 2:].numpy(), [0., 0.])
        self.assertNotEqual(float(training_loss(values, labels, "single_chain")), float(result))

    def test_listwise_prefers_reliably_complete_direction(self):
        labels = torch.tensor([[[[1, 1, 1, 1], [1, 1, 1, 1]], [[1, 1, 1, 1], [1, 1, 0, -1]]]])
        values = torch.zeros(1, 2, 4, requires_grad=True)
        residual = training_loss(values, labels, "repeat_listwise")-training_loss(values, labels, "repeat_chain")
        residual.backward()
        self.assertTrue(torch.all(values.grad[0, 0] < 0))
        self.assertTrue(torch.all(values.grad[0, 1] > 0))

    def test_replay_visits_stop_at_first_verified_chain(self):
        good, bad = [1, 1, 1, 1], [0, -1, -1, -1]
        labels = np.array([[good, bad, bad], [bad, bad, good], [bad, bad, bad]])
        time = np.array([[.2, .1, .3], [.2, .2, .3], [.2, .2, .3]])
        done, visits, seconds = outcomes(labels, time, [0, 2, 1], 2)
        np.testing.assert_array_equal(done, [True, True, False])
        np.testing.assert_array_equal(visits, [1, 2, 2])
        np.testing.assert_allclose(seconds, [.2, .5, .5])

    def test_missing_image_remains_in_denominator(self):
        success = np.ones((3, 2, 4), dtype=int)
        groups = [dict(id="a", tree=1, x=None, y=success, cost=np.ones((3, 2))),
                  dict(id="b", tree=2, x=np.zeros((2, 1)), y=success, cost=np.ones((3, 2)))]
        summary = compare(groups, {"fixed": None, "single_chain": lambda _: np.array([.5, .6])}, 3)
        self.assertEqual(summary["station_rounds"], 6)
        self.assertEqual(summary["possible_with_all_angles"], 6)
        for method in summary["methods"].values():
            self.assertEqual(method["by_budget"]["1"]["verified"], 3)


if __name__ == "__main__":
    unittest.main()
