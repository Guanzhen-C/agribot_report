"""Regression tests for measured timing features and bounded VLA intervention."""

import unittest

import numpy as np

from task_vla_wire import Action, VIEW_SHAPE
from .timing_cues import SensorFrame, displacement, distance_rule, features, measure, rerank


def frame(x=.0, y=.0, opening=.99, axis=(1., 0., 0.)):
    return SensorFrame(np.array([x, y, .4]), np.array(axis), np.full(2, opening), np.zeros(24))


def logits(a, b, top=.65):
    scores = np.full(len(Action), -.87)
    scores[int(a)] = top
    scores[int(b)] = .05
    return scores


class TimingCueTests(unittest.TestCase):
    def test_local_features_ignore_global_translation_and_yaw(self):
        anchor, prior, now = frame(), frame(.02), frame(.074, .004)
        yaw = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        moved = [SensorFrame(yaw@f.xyz+[1., 2., 3.], yaw@f.axis, f.opening, f.visual)
                 for f in (now, prior, anchor)]
        native = features(now, prior, anchor, "progress_supervised")
        np.testing.assert_allclose(native, features(*moved, "progress_supervised"), atol=1e-6)
        self.assertFalse(np.allclose(features(now, prior, anchor, "base_history"), features(*moved, "base_history")))

    def test_no_guard_or_contact_bits_enter_model(self):
        state = np.zeros(24)
        state[:2], state[5] = .99, 1.
        views = np.zeros(VIEW_SHAPE, dtype=np.uint8)
        native = measure(views, state)
        state[20:] = 1.
        views[-1] = 255
        alternate = measure(views, state)
        np.testing.assert_array_equal(features(native, native, native, "progress_supervised"),
                                      features(alternate, alternate, alternate, "progress_supervised"))

    def test_distance_rule_rejects_midway_and_wrong_motion(self):
        origin = frame()
        self.assertEqual(distance_rule(origin, origin), Action.ADVANCE)
        self.assertEqual(distance_rule(frame(.075, .001), origin), Action.CLOSE)
        self.assertIsNone(distance_rule(frame(.047), origin))
        self.assertIsNone(distance_rule(frame(.075, .020), origin))
        self.assertIsNone(distance_rule(frame(.075, opening=.61), origin))
        self.assertIsNone(distance_rule(frame(.075, axis=(0., 1., 0.)), origin))
        np.testing.assert_allclose(displacement(frame(.075, .01), origin), [.075, .01, 1.])

    def test_already_legal_policy_is_unchanged(self):
        good = logits(Action.ADVANCE, Action.CLOSE)
        self.assertIsNone(rerank("pregrasp", good, Action.ADVANCE, Action.ADVANCE))
        good = logits(Action.LEFT, Action.ADVANCE)
        self.assertIsNone(rerank("pregrasp", good, Action.ADVANCE, Action.ADVANCE))

    def test_rescue_is_bounded_and_phase_checked(self):
        early = logits(Action.CLOSE, Action.ADVANCE)
        recovered = rerank("pregrasp", early, Action.ADVANCE, Action.ADVANCE)
        self.assertEqual(recovered["action"], Action.ADVANCE)
        self.assertEqual(recovered["original_action"], Action.CLOSE)
        self.assertAlmostEqual(recovered["margin"], .5)
        self.assertAlmostEqual(early[int(Action.ADVANCE)], .05)
        self.assertIsNone(rerank("pregrasp", early, None, Action.ADVANCE))
        self.assertIsNone(rerank("pregrasp", early, Action.ADVANCE, Action.CLOSE))
        self.assertIsNone(rerank("contact", early, Action.ADVANCE, Action.ADVANCE))
        early[int(Action.CLOSE)] = 1.06
        self.assertIsNone(rerank("pregrasp", early, Action.ADVANCE, Action.ADVANCE))
