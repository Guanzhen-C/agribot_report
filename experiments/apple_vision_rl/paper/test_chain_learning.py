import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .chain_features import GEOMETRY_SIZE, SCHEMA, bake_observation, candidate_features
from .chain_learning import Scorer, counterfactual_pairs, matched_stage_pairs, validate_labels


class ChainLearningTest(unittest.TestCase):
    def test_predecessor_failure_masks_later_stages(self):
        self.assertEqual(validate_labels([1, 0, None, None]), [1, 0, -1, -1])
        for labels in ([1, 0, 0, None], [1, None, 0, None], [0, None, None, 1]):
            with self.assertRaises(ValueError):
                validate_labels(labels)

    def test_same_fruit_pairs_require_different_station_and_loaded_failure(self):
        pairs = counterfactual_pairs(["a", "a", "b", "b", "d", "c"], ["f", "f", "f", "f", "f", "g"],
            np.array([[1, 1, 1, 1], [1, 0, -1, -1], [1, 0, -1, -1], [0, -1, -1, -1],
                      [1, 1, 0, -1], [1, 0, -1, -1]]), seed=1)
        self.assertEqual(pairs.tolist(), [[0, 2]])

    def test_matched_pairs_hold_grasp_angle_fixed(self):
        labels = np.array([[1, 1, 1, 1], [1, 0, -1, -1], [1, 1, 1, 0], [0, -1, -1, -1], [1, 1, 0, -1]])
        pairs = matched_stage_pairs(["a", "a", "b", "b", "c"], ["f"]*5, [[0, -.2]]*4+[[.6, -.2]], labels, seed=4)
        self.assertEqual(pairs.tolist(), [[0, 2]])

    def test_rgbd_seed_uses_valid_image_depth_not_translated_ground_truth(self):
        rgb = np.zeros((48, 64, 3), dtype=np.uint8)
        depth = np.full((48, 64), .6, dtype=np.float32)
        rgb[21:28, 29:36, 0] = 200
        depth[21:28, 29:36] = .36
        center, cloud, quality = bake_observation(rgb, depth, [32, 24], [0, 0, 0, 0, 0, 0, 1], 1.1)
        np.testing.assert_allclose(center, [.392, 0, 0], atol=1e-6)
        self.assertGreater(len(cloud), 100)
        self.assertGreater(quality, 0.)
        with self.assertRaisesRegex(ValueError, "No red depth-supported target"):
            bake_observation(rgb, depth, [13, 12], [0, 0, 0, 0, 0, 0, 1], 1.1)

    def test_candidate_aligned_representation_invariant_to_common_yaw_and_translation(self):
        center, shoulder = np.array([.4, .25, .62]), np.array([.25, 0, .39])
        cloud = center+np.random.default_rng(1).uniform(-.22, .19, (100, 3))
        up = np.array([0, 0, 1.])
        raw = candidate_features(center, cloud, .4, shoulder, up, .6, -.2)
        heading = Rotation.from_euler("z", .72)
        shift = np.array([2, -3, .07])
        shifted = candidate_features(heading.apply(center)+shift, heading.apply(cloud)+shift, .4,
                                     heading.apply(shoulder)+shift, up, .6, -.2)
        np.testing.assert_allclose(raw, shifted, atol=1e-6)

    def test_numpy_deployed_model_multiplies_conditional_probabilities(self):
        shapes = dict(voxels1=(64, GEOMETRY_SIZE), voxels2=(32, 64), kinematics=(16, 10), fusion=(32, 48), output=(4, 32))
        weights = {key: np.zeros(shape if not bias else shape[:1], dtype=np.float32)
                   for name, shape in shapes.items() for suffix, bias in (("weight", False), ("bias", True))
                   for key in (f"{name}.{suffix}",)}
        weights["output.bias"][:2] = math.log(3.)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "portable.npz"
            np.savez(path, schema=SCHEMA, method="paired", **weights)
            scores = Scorer(path).score(np.zeros((2, GEOMETRY_SIZE+10)))
        np.testing.assert_allclose(scores, [.75**2*.5**2]*2, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
