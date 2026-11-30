import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_scout_policy as policy
from . import orchard_shared_scout as scout
from .stem_match_plan import pose_gap


ORIGIN = [0.,0.,0.,0.,0.,0.,1.]


class SharedScoutTests(unittest.TestCase):
    def test_motion_uses_tool_frame_without_changing_closure_pose(self):
        initial = [2.,3.,4.,*Rotation.from_euler("y",.35).as_quat()]
        moved = scout.shifted(initial,[-.01,0.,-.025],[0.,0.,0.])
        dx, turn = pose_gap(initial,moved)
        self.assertAlmostEqual(dx,float(np.hypot(.01,.025)))
        self.assertLess(turn,1e-12)
        self.assertEqual(initial[:3],[2.,3.,4.])

    def test_fixture_evidence_cannot_be_claimed_below_sensor_near_limit(self):
        prior = np.full((5,5),.08)
        actual = prior.copy()
        actual[2,2] = .030
        twig = dict(pose=[.030,0.,0.,0.,0.,0.,1.],radius_m=.002,length_m=.020)
        with patch.object(scout,"wrist",return_value=(np.zeros(3),Rotation.identity())):
            out=scout.measured_fixture((ORIGIN,ORIGIN,prior),(ORIGIN,ORIGIN,actual),twig)
            actual[2,2] = .019
            lost=scout.measured_fixture((ORIGIN,ORIGIN,prior),(ORIGIN,ORIGIN,actual),twig)
        self.assertEqual(out["measured_fixture_pixels"],1)
        self.assertEqual(out["model_crop_pixels"],0)
        self.assertEqual(lost["measured_fixture_pixels"],0)

    def test_short_depth_keeps_edge_pixels_but_not_clipped_depth(self):
        depth = np.full((9,11),.20)
        depth[0,0] = .030
        depth[0,2] = .056
        depth[2,0] = .019
        with patch.object(policy,"wrist",return_value=(np.zeros(3),Rotation.identity())):
            bands = policy.short_depth(depth,ORIGIN)
        self.assertEqual([len(p) for p in bands],[1,2,2])
        self.assertGreater(bands[0][0,1],0.)
        self.assertGreater(bands[0][0,2],0.)

    def test_depth_choice_swaps_with_blocked_side(self):
        a,b = policy.SIDES
        clear = dict(wide=[0.,0.,0.],forecast_s=7.)
        blocked = dict(wide=[1.,1.,1.],forecast_s=6.)
        self.assertEqual(policy.choose({a:blocked,b:clear},"wide_projection"),b)
        self.assertEqual(policy.choose({a:clear,b:blocked},"wide_projection"),a)
        self.assertIsNone(policy.choose({a:blocked,b:blocked},"wide_projection"))

    def test_missing_independent_second_anchor_is_not_terminal_success(self):
        action = dict(second_allowed=False,useful=False,second_s=4.,elapsed_s=7.7)
        row=dict(tree=2,profile="natural",status="available",transition={"aimed_minus":action})
        result=policy.rollout(row,"fixed_minus")
        self.assertFalse(result["went_terminal"])
        self.assertFalse(result["success"])
        self.assertEqual(result["spent_s"],4.)


if __name__=="__main__":
    unittest.main()
