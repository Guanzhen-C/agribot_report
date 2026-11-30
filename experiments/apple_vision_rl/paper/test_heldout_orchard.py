import math
import unittest

from .heldout_missions import build_argv
from .heldout_orchard import eligible_views, straight_path
from .heldout_results import measured_leg, native_pad_counts


def fruit(name, tree, u, xyz, visible=25):
    return dict(site=name,tree=tree,uv=[u,200.],xyz=xyz,visible=visible)


class HeldoutOrchardTest(unittest.TestCase):
    def setUp(self):
        self.left = fruit("target",40,210.,[1.0,1.,.7])
        self.right = fruit("context",40,402.,[1.2,1.,.7])

    def test_paired_order_and_tree_disjointness_apply_to_all_perturbations(self):
        a,b = self.left,self.right
        self.assertEqual(eligible_views([[a,b],[a,b]],"target",set())["side"],"left")
        self.assertEqual(eligible_views([[a,b],[a,b]],"context",set())["side"],"right")
        self.assertIsNone(eligible_views([[a,b],[b,a]],"target",set()))
        self.assertIsNone(eligible_views([[a,b],[a,b]],"target",{40}))

    def test_partly_visible_third_and_close_pair_are_not_silently_dropped(self):
        a,b = self.left,self.right
        c = fruit("third",8,513.,[1.0,1.4,.7],5)
        self.assertIsNone(eligible_views([[a,b,c],[a,b,c]],"target",set()))
        self.assertIsNone(eligible_views([[a,b|dict(uv=[240.,200.])]],"target",set()))
        self.assertIsNone(eligible_views([[a],[a|dict(visible=16)]],"target",set()))
        self.assertEqual(eligible_views([[a],[a]],"target",set())["context_site"],None)

    def test_start_and_exit_paths_physically_point_forward(self):
        park = [3.,5.,math.pi]
        first = straight_path(park,-1,.025)["path"]
        last = straight_path(park,1,.025)["path"]
        self.assertEqual(first[-1],park)
        self.assertEqual(last[0],park)
        self.assertGreater(first[0][0],first[-1][0])
        self.assertGreater(last[0][0],last[-1][0])
        self.assertAlmostEqual(math.dist(first[0][:2],first[-1][:2]),1.65)

    def test_solo_trial_does_not_inherit_a_paired_instruction(self):
        park = [3.,5.,0.]
        template = ["--context-site","previous_context","--instruction-side","left","--site","previous",
                    "--start","1","2","0","--park","2","2","0","--exit","3","2","0","--cargo-pose-curve"]
        candidate = dict(site="fresh",park=park,view=dict(context_site=None,side=None),
                         ingress=dict(selected=straight_path(park,-1,.025)),egress=dict(selected=straight_path(park,1,.025)))
        flags = build_argv(template,candidate)
        self.assertNotIn("--context-site",flags)
        self.assertNotIn("--instruction-side",flags)
        self.assertNotIn("--cargo-pose-curve",flags)
        self.assertEqual(flags[flags.index("--site")+1],"fresh")
        self.assertIn("--instruction-side",template)

    def test_contacts_require_the_expected_stem_and_original_pad(self):
        apple = "harvest_apple_8"
        stem = apple+"::fruit::grasp_stem"
        p1 = "hil_ackermann::manipulator_finger1::stem_soft_pad_collision"
        p2 = "hil_ackermann::manipulator_finger2::stem_soft_pad_collision"
        event = dict(sim_time=5.,contacts={"1":[(4.9,[p1,stem]),(4.1,[p1,stem])],"2":[(5.,[p2,stem]),(5.,[p2,apple+"::fruit::fruit_body"])]})
        self.assertEqual(native_pad_counts(event,apple),[1,1])
        self.assertEqual(native_pad_counts(event,"other"),[0,0])

    def test_native_leg_needs_measured_brake_pose_and_drift(self):
        phase = "mobile_to_pickup"
        events = [dict(event="registered_arc_brake",phase=phase),
                  dict(event="mobile_leg_observed",phase=phase,actual_pose=[1.64,0.],travel_displacement_m=1.64,
                       position_error_m=.03,angle_error_rad=.04),
                  dict(event="mobile_stationary_verified",phase=phase,drift_m=.001)]
        self.assertEqual(measured_leg(events,phase,[0.,0.])["travel_m"],1.64)
        self.assertIsNone(measured_leg(events[1:],phase,[0.,0.]))
        with self.assertRaisesRegex(ValueError,"does not corroborate"):
            measured_leg(events,phase,[.019,0.])


if __name__=="__main__":
    unittest.main()
