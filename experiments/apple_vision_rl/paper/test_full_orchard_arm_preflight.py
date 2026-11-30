"""Keep estimated arm feasibility separate from pickups and original inventory."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from .full_orchard_arm_preflight import local_fruit, prefer_options, qualify


class FullOrchardArmPreflightTest(unittest.TestCase):
    def test_hint_ranks_queries_but_does_not_prove_the_loaded_chain(self):
        def hints(angles):
            return [dict(angle=angle, error=None if angle == (.3, -.2) else "no IK hint") for angle in angles]

        oracle = SimpleNamespace(start_valid=True, screen_approaches=hints,
                                 check=Mock(side_effect=[dict(labels=[1, 0, None, None]),
                                                         dict(labels=[1, 1, 1, 1])]))
        receipt = qualify(oracle, 2)
        self.assertEqual(receipt["state"], "complete_chain_found")
        self.assertEqual(receipt["angle"], (0., -.2))
        self.assertEqual([c.args for c in oracle.check.call_args_list], [(.3, -.2), (0., -.2)])

    def test_stow_collision_does_not_probe_any_wrist_motion(self):
        oracle = SimpleNamespace(start_valid=False, start_contacts=[("wood", "link")],
                                 screen_approaches=Mock(), check=Mock())
        self.assertEqual(qualify(oracle, 4),
                         dict(state="stow_collision", contacts=[("wood", "link")], checked=[]))
        oracle.check.assert_not_called()
        oracle.screen_approaches.assert_not_called()

    def test_preserve_unresolved_original_fruit_and_prefer_proven_park_options(self):
        first, second = dict(pose=[1., 2., 3.]), dict(pose=[4., 5., 6.])
        coverage = dict(rows=[dict(site="a", parks=[first, second]), dict(site="b", parks=[second])])
        choices = [dict(site="a", passing=[dict(park=second)]), dict(site="b", passing=[])]
        updated = prefer_options(coverage, choices)
        self.assertEqual(updated["loaded_preflight_eligible"], ["a"])
        self.assertEqual(updated["rows"][0]["parks"], [second])
        self.assertEqual(coverage["rows"][0]["parks"], [first, second])
        self.assertEqual(updated["rows"][1], coverage["rows"][1])

    def test_calibration_ignores_prior_picked_stem_without_erasing_current_target(self):
        sites = [dict(site=site, socket_pose=point) for site, point in
                 (("picked", [1., 2., .8]), ("neighbor", [1.1, 2.1, .8]),
                  ("visual_only", [1.05, 2., .9]),
                  ("high", [1., 2., 2.5]), ("far", [4., 5., .8]), ("test", [1.4, 2.4, .8]))]
        nearby = local_fruit(sites, "test", [1., 2.], {"picked", "neighbor", "high", "far"},
                             removed=["picked", "test"])
        self.assertEqual([r["site"] for r in nearby], ["neighbor", "test"])
