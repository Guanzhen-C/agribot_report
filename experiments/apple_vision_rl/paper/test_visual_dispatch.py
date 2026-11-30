import json
import unittest

import numpy as np

from task_vla_wire import Action
from .fruit_target import bind, candidates
from .pregrasp_retry import MAX_OBSERVATIONS, MIN_SPACING_NS, PregraspRetry


def scores(**changes):
    result = [-1.] * len(Action)
    for name, value in changes.items():
        result[Action[name]] = value
    return result


class PregraspRetryTest(unittest.TestCase):
    def setUp(self):
        self.decision = PregraspRetry(.12)
        self.premature = scores(CLOSE=.45, ADVANCE=-.35, LEFT=-.88, RIGHT=-.92)

    def sample(self, i, vector=None, action=Action.CLOSE, tcp=(.32, .10, .64)):
        t = 10_000+MIN_SPACING_NS*i
        return self.decision.observe((t, t+10_000), tcp, action, self.premature if vector is None else vector)

    def test_premature_close_is_never_selected_even_if_it_still_wins(self):
        self.assertIsNone(self.sample(0))
        self.assertEqual(self.sample(1), Action.ADVANCE)

    def test_stale_or_moved_observations_cannot_qualify(self):
        self.sample(0)
        with self.assertRaisesRegex(RuntimeError, "Fresh, stationary"):
            self.sample(0)
        with self.assertRaisesRegex(RuntimeError, "Fresh, stationary"):
            self.sample(1, tcp=(.36, .10, .64))

    def test_low_evidence_and_disagreement_do_not_grant_a_motion(self):
        self.assertIsNone(self.sample(0, scores(CLOSE=.6, ADVANCE=-.6)))
        self.assertIsNone(self.sample(1, scores(LEFT=.5, ADVANCE=.2), Action.LEFT))
        self.assertIsNone(self.sample(2, scores(ADVANCE=.5, LEFT=.2), Action.ADVANCE))
        with self.assertRaisesRegex(RuntimeError, "budget exhausted"):
            self.sample(MAX_OBSERVATIONS)


class TargetQualificationTest(unittest.TestCase):
    def test_bounded_calibrated_rgbd_component_is_serializable(self):
        probability = np.zeros((120, 160), dtype=np.float32)
        probability[51:70, 72:89] = .85
        depth = np.full((240, 320), .37, dtype=np.float32)
        result, = candidates(probability, depth, [.08, 0., .65, 0., 0., 0., 1.], 1.25, [.25, 0., .384], .65)
        self.assertTrue(json.loads(json.dumps(result))["coarse_reach"])
        self.assertEqual(result["uv"], [160, 120])
        self.assertAlmostEqual(result["center_in_base"][0], .482, places=4)
        depth[102:140, 144:178:2] = np.nan
        self.assertFalse(candidates(probability, depth, [.08, 0., .65, 0., 0., 0., 1.], 1.25, [.25, 0., .384], .65))

    def test_simulation_binding_never_substitutes_a_distant_or_ambiguous_object(self):
        selected = {"center_in_base": [.44, .03, .60]}
        self.assertEqual(bind(selected, {"true": [.438, .04, .614], "other": [.8, .31, .04]})[0], "true")
        with self.assertRaisesRegex(ValueError, "does not match"):
            bind(selected, {"other": [.5, .1, .62]})
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            bind(selected, {"one": [.442, .04, .60], "other": [.436, .026, .60]})
