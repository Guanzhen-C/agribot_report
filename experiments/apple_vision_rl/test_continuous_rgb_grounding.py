"""Visually supported supervision and the native continuous action contract."""

from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from .continuous_grounded_actor import condition_prefix
from .continuous_rgb_grounding import RGBGrounding
from .continuous_rgb_targets import body_pixels, expand_test_trees, sized_rgb, split_role
from .continuous_policy_wire import decode, encode


class TestContinuousGrounding(unittest.TestCase):
    def test_depth_rejects_foreground_with_the_same_colour(self):
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        rgb[225:256, 305:336] = (65, 16, 15)
        depth = np.full((480, 640), .465, dtype=np.float32)
        label = body_pixels(rgb, np.array([.5, 0., 0.]), 1.1, depth)
        self.assertIsNotNone(label)
        self.assertEqual(label["uv"], [320., 240.])
        self.assertTrue(label["depth_verified"])
        self.assertIsNone(body_pixels(rgb, np.array([.5, 0., 0.]), 1.1, depth-.10))
        self.assertIsNone(body_pixels(rgb, np.array([.5, .9, 0.]), 1.1))

    def test_calibrated_image_keeps_the_runtime_letterbox(self):
        sample = np.full((480, 640, 3), 80, dtype=np.uint8)
        image = sized_rgb(sample)
        self.assertEqual(image.shape, (3, 256, 256))
        self.assertTrue((image[:, 32:224] == 80).all())
        self.assertFalse(image[:, :32].any() or image[:, 224:].any())

    def test_trees_cannot_reenter_training_after_withholding(self):
        ledger = {"sites": {str(i): {"tree": i, "full_route": True} for i in range(10)}}
        trees = expand_test_trees(ledger, {3}, 4)
        self.assertEqual(len(trees), 5)
        self.assertIn(3, trees)
        self.assertTrue(all(split_role(i, trees) == "test" for i in trees))
        self.assertTrue(all(split_role(i, trees) != "test" for i in set(range(10))-trees))

    def test_prefix_residual_changes_only_the_state_token(self):
        prefix = torch.arange(30., dtype=torch.float32).reshape(2, 5, 3)
        zero = condition_prefix(prefix, torch.zeros(2, 3))
        self.assertTrue(torch.equal(zero, prefix))
        modified = condition_prefix(prefix, torch.ones(2, 3))
        self.assertTrue(torch.equal(modified[:, :-1], prefix[:, :-1]))
        self.assertTrue(torch.equal(modified[:, -1], prefix[:, -1]+1))

    def test_image_branch_and_transport_need_no_target_pose_or_stage(self):
        torch.set_num_threads(2)
        model = RGBGrounding()
        x = torch.zeros(2, 3, 256, 256)
        eyes = torch.arange(2)
        maps = model.map(x, eyes)
        self.assertEqual(tuple(model.readout(maps).shape), (2, 5))
        self.assertTrue((maps[:, :4] == -1.e4).all() and (maps[:, 28:] == -1.e4).all())
        loss = model.loss(x, eyes, torch.tensor([[110., 144.], [90., 130.]]))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        command = encode(np.zeros((2, 3, 256, 256), dtype=np.uint8),
                         [.2, .3, .4, 0., 0., 0., 1., .01], "Pick a reachable apple.")
        decode(command)
        with self.assertRaises(ValueError):
            decode(command | {"stage": "CLOSE"})


if __name__ == "__main__":
    unittest.main()
