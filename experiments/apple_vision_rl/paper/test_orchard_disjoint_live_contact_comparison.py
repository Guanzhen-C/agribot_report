from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import orchard_disjoint_live_contact_comparison as study
from . import orchard_disjoint_solver_diagnostic as stops
from . import orchard_native_pair_training_regression as regression
from .joint_stations import save


class DisjointContactTests(unittest.TestCase):
    def protocol(self, selector, park=study.PARK):
        return dict(case=dict(selector=selector, park_id=park))

    def native(self, supported=True):
        def decide(*_):
            return [dict(features=dict(x=[0.0]), trim_m=v, score=.1 if i == 0 else .9)
                    if supported or i == 0 else dict(features=None, trim_m=v)
                    for i, v in enumerate(study.MENU_M)], (1 if supported else None)
        return decide

    def test_candidate_geometry_is_unchanged_and_scoring_selects_a_real_option(self):
        mode = regression.fitted.CONSISTENT
        wrapper = regression.ranked(self.native(), None, study.PARK)
        with patch.object(regression.fitted, "score", side_effect=[{mode: {"score": .87}}, {mode: {"score": .12}}]):
            rows, choice = wrapper(self.protocol(mode), [], [], [], None, ({}, 0.))
        self.assertEqual(choice, 0)
        self.assertEqual([r["trim_m"] for r in rows], list(study.MENU_M))
        self.assertEqual([r["score"] for r in rows], [.87, .12])

    def test_missing_sensor_descriptor_is_not_a_failed_contact_or_a_forced_rank(self):
        mode = regression.fitted.CONSISTENT
        wrapper = regression.ranked(self.native(False), None, study.PARK)
        with patch.object(regression.fitted, "score") as score:
            views, choice = wrapper(self.protocol(mode), [], [], [], None, ({}, 0.))
        self.assertIsNone(choice)
        self.assertIsNone(views[1]["features"])
        score.assert_not_called()

    def test_same_descriptor_score_tie_abstains_and_original_control_remains_unchanged(self):
        mode = regression.fitted.CYLINDER
        wrapper = regression.ranked(self.native(), None, study.PARK)
        with patch.object(regression.fitted, "score", return_value={mode: {"score": .5}}):
            self.assertIsNone(wrapper(self.protocol(mode), [], [], [], None, ({}, 0.))[1])
        self.assertEqual(wrapper(self.protocol(study.METHODS[0]), [], [], [], None, ({}, 0.))[1], 1)
        with self.assertRaises(ValueError):
            wrapper(self.protocol(mode, "unregistered"), [], [], [], None, ({}, 0.))

    def test_evaluation_tree_cannot_be_in_any_refit(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            save(path / "fit.json", dict(trees=[study.TREE], seeds=list(regression.LIVE.endpoint.SEEDS)))
            with self.assertRaisesRegex(ValueError, "evaluated tree"):
                regression.get_refit(path, study.TREE)

    def test_iteration_treatment_has_both_orders_and_same_repeats(self):
        self.assertEqual(stops.ORDER, ((1, 50), (1, 150), (2, 150), (2, 50)))


if __name__ == "__main__":
    unittest.main()
