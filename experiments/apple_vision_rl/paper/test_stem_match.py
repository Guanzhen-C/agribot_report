"""Check matched interventions, independence and camera-in-shell observables."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .stem_center_line import estimate, proposed_shift
from .stem_match_eval import matched
from .stem_match_observe import camera_points, jaw_profile
from .stem_match_plan import ANGLES_DEG, branch_point, comparable, pose_gap, pivot, schedule


class StemMatchTests(unittest.TestCase):
    def test_pivot_moves_contact_point_but_not_original_branch(self):
        fruit = [3., -2., .65, *Rotation.from_euler("z",.3).as_quat()]
        length = .04
        a = pivot(fruit,length,[0.,1.,0.],18)
        b = pivot(fruit,length,[0.,1.,0.],-18)
        for next_pose in (a,b):
            np.testing.assert_allclose(branch_point(fruit,length),branch_point(next_pose,length),atol=1e-12)
            self.assertAlmostEqual(pose_gap(fruit,next_pose)[1],np.deg2rad(18))
        self.assertAlmostEqual(a[1]-fruit[1],-(b[1]-fruit[1]))
        self.assertGreater(abs(a[1]-fruit[1]), .01)

    def test_invalid_axis_or_larger_experiment_cannot_move_fruit(self):
        p = [1.,2.,3.,0.,0.,0.,1.]
        with self.assertRaises(ValueError):
            pivot(p,.04,[0.,0.,1.],18)
        with self.assertRaises(ValueError):
            pivot(p,.04,[0.,1.,0.],35)

    def test_pair_requires_measured_base_and_terminal_alignment(self):
        p = [1.,2.,3.,0.,0.,0.,1.]
        dx = [1.001,2.,3.,0.,0.,0.,1.]
        bad = [1.002,2.,3.,0.,0.,0.,1.]
        moved = [1.,2.01,3.,0.,0.,0.,1.]
        self.assertTrue(comparable(p,p,dx,p))
        self.assertFalse(comparable(p,p,bad,p))
        self.assertFalse(comparable(p,p,dx,moved))
        rows = [dict(bilateral=True,station="a",tcp=p,base=p),dict(bilateral=False,station="a",tcp=dx,base=p),
                dict(bilateral=False,station="b",tcp=dx,base=p),dict(bilateral=False,station="a",tcp=bad,base=p)]
        self.assertEqual(matched(rows),[(0,1)])

    def test_depth_profile_is_invariant_to_left_and_right_reflection(self):
        points = np.array([[-.03,.001,.074]]*60+[[-.02,-.007,.077]]*30+[[-.02,.0093,.077]])
        alternate = points*[1.,-1.,1.]
        x,score,support = jaw_profile(points)
        z,s,q = jaw_profile(alternate)
        np.testing.assert_array_equal(x,z)
        self.assertEqual((score,support),(s,q))
        self.assertEqual(support,90)
        self.assertAlmostEqual(score,2/3)
        self.assertEqual(jaw_profile(np.zeros((0,3)))[1],-1.)

    def test_nan_and_infinite_depth_do_not_count_as_visual_evidence(self):
        depth = np.full((480,640),np.nan)
        depth[0,0] = np.inf
        depth[240,320] = .15
        points = camera_points(depth)
        self.assertEqual(points.shape,(1,3))
        self.assertTrue(np.isfinite(points).all())

    def test_signed_correction_is_bounded_and_abstains_without_support(self):
        rgb = np.zeros((480,640,3),dtype=np.uint8)
        ranges = np.full((480,640),np.nan)
        self.assertIsNone(proposed_shift(estimate(rgb,ranges)))
        self.assertEqual(proposed_shift(dict(valid=True,offset_m=.0008)),0.)
        self.assertAlmostEqual(proposed_shift(dict(valid=True,offset_m=-.004)),-.0032)
        self.assertEqual(proposed_shift(dict(valid=True,offset_m=.008)),.005)

    def test_schedule_preserves_neutral_repetition_and_fixed_conditions(self):
        one = schedule(4,137)
        self.assertEqual(one,schedule(4,137))
        self.assertEqual([one[i]["angle_deg"] for i in (0,-1)],[0,0])
        self.assertEqual(sorted(o["angle_deg"] for o in one[1:-1]),list(ANGLES_DEG))
