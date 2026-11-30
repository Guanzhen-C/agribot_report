import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_fixture_feasibility as fixtures
from .orchard_matched_fixture_capture import in_base
from .stem_match_plan import pose_gap
from .terminal_view_capture import compose


class FixtureFeasibilityTests(unittest.TestCase):
    def test_one_early_anchor_can_be_blocked_but_never_the_other_side_or_terminal(self):
        blocked = np.zeros((4,2,3))
        blocked[0,0,0] = .35
        blocked[1,0,1], blocked[1,1,1] = .35,.15
        blocked[2,0,1], blocked[2,0,2] = .35,.11
        blocked[3,0,1] = .2
        _, admitted = fixtures.score_fixture(blocked,0)
        self.assertEqual(admitted.tolist(),[True,False,False,False])

    def test_candidate_sizes_survive_both_directions(self):
        class ClearWood:
            def occluded(self, eye, points):
                return np.full(len(points),False)

        def pose(y,z):
            return [0.,y,z,0.,0.,0.,1.]

        poses = [[pose(s*.023,-.08),pose(s*.024,-.062),pose(0.,0.)] for s in (-1,1)]
        with patch.object(fixtures,"RADIUS_M",(.0026,)),patch.object(fixtures,"LENGTH_M",(.028,)):
            a, options = fixtures.optically_distinct(poses,pose(0.,0.),.05,ClearWood())
        self.assertEqual(a,[[1.,1.,1.],[1.,1.,1.]])
        for i,role in enumerate(fixtures.SIDES):
            self.assertGreater(len(options[role]),0)
            self.assertTrue(all(v["shape"]=="2600_28" for v in options[role]))
            self.assertTrue(all(fixtures.score_fixture(np.array([v["predicted_added"]]),i)[1][0]
                                for v in options[role]))

    def test_sample_interior_keeps_all_other_joints_and_refines_large_steps(self):
        row = dict(joints=["b","a"],points=[{"q":[.2,.1]},{"q":[.4,.2]}])
        points = fixtures.trajectory_samples([None,row],["a","b","jaw"],[.1,.2,.0089])
        self.assertEqual(points[:3],[[.1,.2,.0089],[.1,.2,.0089],[.2,.4,.0089]])
        self.assertTrue(all(x[2]==.0089 for x in points))
        self.assertLessEqual(np.diff(sorted({x[1] for x in points})).max(),fixtures.JOINT_STEP_RAD)

    def test_world_pose_is_invariant_after_base_conversion(self):
        body = [2.,4.,.5,*Rotation.from_euler("xyz",[.1,.6,.7]).as_quat()]
        expected = [.5,-.1,.4,*Rotation.from_euler("xyz",[-.3,.2,.1]).as_quat()]
        self.assertLess(max(pose_gap(in_base(compose(body,expected),body),expected)),1e-12)


if __name__=="__main__":
    unittest.main()
