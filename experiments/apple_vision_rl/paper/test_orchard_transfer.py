from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from .joint_routes import arc
from .early_stem_visibility_recovery import propose_without_terminal_mask
from .orchard_transfer_cohort import pocket_distance
from .orchard_transfer_evidence import summarize
from .orchard_transfer_trials import assigned_condition,edit_lighting,revised_ingress


class IndependentOrchardTest(unittest.TestCase):
    def test_parking_prior_mirrors_only_the_side(self):
        self.assertAlmostEqual(pocket_distance([.3,-.2,.7],[[.3,.2,.7]]),0.)
        self.assertGreater(pocket_distance([-.3,-.2,.7],[[.3,.2,.7]]),.5)

    def test_changed_start_preserves_approach_goal_and_curvature(self):
        goal=[2.,3.,.4]
        k=.28
        ctx=dict(park=goal,ingress=dict(selected=dict(arc_length_m=1.65,curvature_m_inv=k,
                                                    path=[arc(goal,k,-1.65),goal])))
        x=revised_ingress(ctx,.12)["ingress"]["selected"]
        self.assertAlmostEqual(x["arc_length_m"],1.77)
        self.assertEqual(x["path"][-1],goal)
        self.assertEqual(x["curvature_m_inv"],k)
        np.testing.assert_allclose(arc(x["path"][0],k,x["arc_length_m"]),goal,atol=1e-12)
        self.assertNotEqual(ctx["ingress"]["selected"]["path"][0],x["path"][0])
        with self.assertRaises(ValueError):
            revised_ingress(ctx,.5)

    def test_conditions_are_fixed_and_have_both_directions(self):
        a=[assigned_condition(t) for t in range(100)]
        self.assertEqual(a,[assigned_condition(t) for t in range(100)])
        self.assertEqual({x["light"] for x in a},{"native_daylight","side_overcast"})
        self.assertEqual({x["ingress_delta_m"] for x in a},{-.14,.12})

    def test_light_changes_without_environment_substitution(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"world.sdf"
            root=ET.Element("sdf")
            w=ET.SubElement(root,"world")
            sun=ET.SubElement(w,"light",name="sun",type="directional")
            ET.SubElement(sun,"direction").text="-0.5 -0.5 -1"
            ET.SubElement(sun,"diffuse").text="1 1 1 1"
            sky=ET.SubElement(w,"scene")
            ET.SubElement(sky,"ambient").text="1 1 1 1"
            ET.SubElement(w,"model",name="original_tree")
            ET.ElementTree(root).write(path)
            unchanged=path.read_bytes()
            edit_lighting(path,"native_daylight")
            self.assertEqual(path.read_bytes(),unchanged)
            edit_lighting(path,"side_overcast")
            world=ET.parse(path).find("world")
            self.assertEqual(world.find("model").get("name"),"original_tree")
            self.assertEqual(world.findtext("light/direction"),"0.62 -0.28 -0.72")

    def test_screen_failure_stays_in_stratum_denominator(self):
        registry=[dict(tree=1,stratum="s",status="scheduled"),dict(tree=4,stratum="s",status="no_station")]
        record=dict(tree=1,stratum="s",view={"acquired":False},mobile={"full_task":False},
                    first_outcome="wrist_or_correct_target")
        rows=[record|dict(mode=m) for m in ("shortest","mechanical_q")]
        result=summarize(rows,registry)["s"]
        self.assertEqual(result["registered"],2)
        self.assertEqual(result["scheduled"],1)
        self.assertEqual(result["mechanical_q"]["complete"],0)
        with self.assertRaises(ValueError):
            summarize(rows[1:],registry)

    def test_early_only_motion_proposal_rejects_stale_or_disagreeing_pairs(self):
        def anchor(i):
            return dict(stamp=i,tcp=[i*.029,0.,0.,0.,0.,0.,1.],path=f"camera_{i}",span_m=.03)
        a,b,c=[anchor(i) for i in range(3)]
        with patch("experiments.apple_vision_rl.paper.early_stem_visibility_recovery.persistent") as check:
            self.assertFalse(propose_without_terminal_mask([a,a],{})["valid"])
            check.assert_not_called()
            check.return_value=dict(valid=True,offset_m=-.004)
            result=propose_without_terminal_mask([a,b],{})
            self.assertTrue(result["valid"])
            self.assertEqual(result["support_paths"],["camera_0","camera_1"])
            check.assert_called_once_with([a,b],{},fragment=False)
            check.side_effect=[dict(valid=True,offset_m=h) for h in (-.004,-.002,.003)]
            self.assertFalse(propose_without_terminal_mask([a,b,c],{})["valid"])


if __name__=="__main__":
    unittest.main()
