"""Exercise the common-action bound and independent orchard assets."""

import unittest

import numpy as np

from .orchard_cross_stage_parks import best_pair
from .orchard_front_occlusion_pair import foreground_depth
from .orchard_geometry_benchmark import Mesh,make_tree
from .orchard_parked_wrist_diagnostic import parked_argv
from .orchard_wrist_reacquisition import may_aim


class RobustActions(unittest.TestCase):
    def test_different_pairs_in_two_arrivals_are_not_robust(self):
        scores=[[.9,.7,.0],[.0,.7,.9]]
        robust,_=best_pair(scores,np.eye(3))
        self.assertEqual(robust,0.)

    def test_pair_score_is_the_worst_of_two_distinct_actions(self):
        robust,pair=best_pair([[.9,.8,.6],[.4,.8,.3]],np.eye(3))
        self.assertEqual(pair,[0,1])
        self.assertEqual(robust,.4)

    def test_duplicate_orientations_do_not_count_as_two(self):
        robust,pair=best_pair([[.8,.9]],[[1.,0.,0.],[1.,0.,0.]])
        self.assertEqual((robust,pair),(0.,[]))


class PassiveFrames(unittest.TestCase):
    def test_matched_depth_discriminates_new_foreground(self):
        raw=np.full((9,9),.39)
        absent=np.full((9,9),.51)
        absent[3:5,3:5]=np.nan
        result=foreground_depth(raw,absent,[4,4])
        self.assertEqual(result["paired_pixels"],21)
        self.assertEqual(result["body_nearer_pixels"],21)
        self.assertAlmostEqual(result["median_body_nearer_m"],.12)

    def test_previous_hint_is_bounded_and_requires_actual_parking(self):
        data=[.51,-.33,.49]
        self.assertTrue(may_aim(data,True,[.028,.03]))
        self.assertFalse(may_aim(data,False,[.0,.0]))
        self.assertFalse(may_aim(data,True,[.115,.03]))
        self.assertFalse(may_aim(data,True,[.028,.26]))
        self.assertFalse(may_aim([.40,float("nan"),.45],True,[.0,.0]))

    def test_diagnostic_removes_every_driving_flag(self):
        flags=["--site","background_772","--start","0","0","0","--park","1","0","0",
               "--exit","2","0","0","--verify-map-path","--observed-egress","--predictive-egress-stop"]
        self.assertEqual(parked_argv(flags),["--site","background_772","--park","1","0","0","--parked-only"])
        self.assertIn("--start",flags)


class IndependentGeometry(unittest.TestCase):
    def test_each_fruit_attachment_is_a_vertex_of_its_native_capped_twig(self):
        signatures=[]
        for kind in ("central_leader","open_v"):
            w,leaves=Mesh(),Mesh()
            anchors=make_tree(kind,np.random.default_rng(99),np.array([0.,0.,.025]),.1,w,leaves)
            self.assertEqual(len(anchors),3)
            self.assertGreater(len(leaves.faces),500)
            self.assertTrue(all(a.tolist() in w.vertices for a in anchors))
            self.assertTrue(all(len(set(tri))==3 and max(tri)<len(w.vertices) for tri in w.faces))
            signatures.append(w.vertices)
        self.assertNotEqual(*signatures)
