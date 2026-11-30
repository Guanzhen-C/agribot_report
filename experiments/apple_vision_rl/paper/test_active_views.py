import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from task_vla_wire import GripFeedback, RESEARCH_SCHEMA, VIEW_SHAPE, encode_feedback
from .active_views import FEATURE_DIM, OFFSETS, certify, legal_successors, observation_features, wrong_or_right
from .view_consensus import repeated_pair
from .view_q import Step, ViewValue, checkpoint, fit_policy, replay, sampled_levels, vector


def record(x, points):
    return dict(base=[x, 0., 0., 0., 0., 0., 1.], features=np.zeros(FEATURE_DIM, dtype=np.float32),
                candidates=[dict(uv=[u, 101], center_in_base=[world-x, .2, .65], coarse_reach=True,
                                 confidence=.93, corroborating_pixels=63, distance_to_shoulder_m=.33)
                            for u, world in points])


class ActiveViewsTest(unittest.TestCase):
    def test_forward_budget_and_map_filter(self):
        valid = [True, False, True, True, True]
        self.assertEqual(legal_successors(0, valid), [2, 3])
        self.assertEqual(legal_successors(2, valid), [4])
        self.assertEqual(legal_successors(4, valid), [])

    def test_partial_detection_cannot_silently_swap_in_another(self):
        first = record(0., [(40, .62)])
        only, anchor = certify(first["candidates"], first["base"])
        self.assertIsNone(only)
        second = record(.2, [(42, .76), (128, .92)])
        self.assertIsNone(certify(second["candidates"], second["base"], anchor)[0])
        second = record(.2, [(42, .62), (128, .92)])
        self.assertEqual(wrong_or_right(certify(second["candidates"], second["base"], anchor)[0],
                                       [[.62, .2, .65], [.92, .2, .65]], second["base"]), 1)

    def test_repeat_evidence_never_cherry_picks_among_three_stable_objects(self):
        first = record(0., [(40, .62), (120, .92)])
        second = record(.2, [(42, .62), (90, .76), (128, .92)])
        self.assertEqual([r["uv"][0] for r in repeated_pair(second, [first], None)], [42, 128])
        first = record(0., [(40, .62), (90, .76), (120, .92)])
        self.assertIsNone(repeated_pair(second, [first], None))

    def test_replay_budget_and_model_input_do_not_use_future_candidates(self):
        initial = record(0., [(40, .62)])
        empty = record(.2, [])
        good = record(.36, [(40, .62), (120, .92)])
        archive = dict(tree=1, replica=0, stratum="unseen", expected_centers=[[.62, .2, .65], [.92, .2, .65]],
                       frames=[initial, empty, good, record(.52, []), record(.68, [])])
        def policy(current, remaining, legal):
            self.assertIsInstance(current, Step)
            self.assertEqual(current.result, "seek")
            self.assertEqual(remaining, 2)
            self.assertIn(2, legal)
            return 2
        found = replay(archive, policy)
        self.assertEqual(found["outcome"], "correct")
        self.assertEqual(found["travel_m"], .36)
        self.assertLessEqual(len(found["steps"]), 2)

    def test_q_checkpoint_is_identical_to_the_fitted_network(self):
        archive = dict(tree=1, replica=0, stratum=None, expected_centers=[[.62, .2, .65], [.92, .2, .65]],
                       frames=[record(index, []) for index in OFFSETS])
        levels = sampled_levels([archive | {"tree": i} for i in range(9)])
        models, _ = fit_policy(levels, "matched_view_q", 319, 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "view_model.npz"
            checkpoint(path, models, True)
            replay_model = ViewValue(path)
            state, child, _ = levels[2][0]
            with torch.no_grad():
                expected = models[2](torch.from_numpy(vector(state, child.view, 2, True))).item()
            self.assertAlmostEqual(replay_model.scores(state, 2, [child.view])[0], expected, places=5)

    def test_feature_dimension_and_finite_for_sparse_depth(self):
        depth = np.full((240, 320), float("nan"))
        depth[104:120, 125:139] = .41
        probability = np.zeros((120, 160))
        features = observation_features(depth, probability, [])
        self.assertEqual(features.shape, (FEATURE_DIM,))
        self.assertTrue(np.isfinite(features).all())

    def test_selection_rebases_only_the_stow_distance_not_measured_joints(self):
        compact = [-.55, .5, 1.45, 0., 0., 0.]
        feedback = np.zeros(24, np.float32)
        feedback[8:20] = np.r_[np.sin(compact), np.cos(compact)]
        pictures = np.zeros(VIEW_SHAPE, np.uint8)
        _, standard = encode_feedback(feedback, pictures, GripFeedback(), RESEARCH_SCHEMA)
        _, rebased = encode_feedback(feedback, pictures, GripFeedback(), RESEARCH_SCHEMA, transit_reference=compact)
        self.assertGreater(standard[-2], 2.)
        self.assertAlmostEqual(rebased[-2], 0., places=6)
        np.testing.assert_array_equal(standard[:-2], rebased[:-2])
        self.assertEqual(standard[-1], rebased[-1])
