from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from .chain_oracle import FINGERS
from .contact_trial import VALIDATION_GROUP, add_validation_group
from .orchard_canonical_observability import NSELECT
from .orchard_guarded_anchor_schedule import along_ray
from .orchard_guarded_handoff import ACTION_SOURCE, choose
from .orchard_guarded_mobile import evidence
from .orchard_phase_probe import MAX_WALL_NS


class GuardedHandoffTests(unittest.TestCase):
    def setUp(self):
        self.weights = dict(mean=[0.]*NSELECT,scale=[1.]*NSELECT,
            ensemble=[[dict(w=np.zeros((2,NSELECT)).tolist(),b=[2.,1.])]])
        self.options = dict(stay=dict(x=[4.]*NSELECT,projected=1.,planned_s=3.),
                            retreat=dict(x=[4.]*NSELECT,projected=.1,planned_s=6.))

    def test_deadline_applies_to_both_selectors(self):
        self.assertEqual(choose("geometry",self.weights,self.options,0,0)[0],"retreat")
        for role in ("geometry","learned"):
            self.assertEqual(choose(role,self.weights,self.options,3_000_000_000,0)[0],"stay")
            self.assertEqual(choose(role,self.weights,self.options,0,MAX_WALL_NS),(None,{}))

    def test_low_support_geometry_uses_the_original_retreat_fallback(self):
        self.options["retreat"].update(projected=1.,x=[0.]*NSELECT)
        self.options["stay"]["projected"] = 0.
        self.assertEqual(choose("geometry",self.weights,self.options,0,0)[0],"retreat")

    def test_native_trial_cannot_claim_a_research_permit(self):
        row = dict(event="guarded_handoff_permit",contact_authority=False)
        with self.assertRaisesRegex(ValueError,"not be reported as native"):
            evidence(dict(role="native"),[row],Path("."),{},None)

    def test_research_authority_cannot_close_the_jaws(self):
        row = dict(event="task_policy_step",action="CLOSE",accepted=True,guard_state="at_stem",
                   action_source=ACTION_SOURCE,policy="SmolVLA")
        with self.assertRaisesRegex(ValueError,"original terminal decision"):
            evidence(dict(role="learned"),[row],Path("."),{},None)

    def test_ray_waypoints_retain_pose_and_original_independent_spacing(self):
        canonical = np.array([0.,0.,0.,0.,0.,0.,1.])
        observed = np.array([0.,.012,-.002,0.,0.,0.,1.])
        a,b = along_ray(observed,canonical,np.array([0.,0.,1.]))
        np.testing.assert_allclose([a[2],b[2]],[.005,.027],rtol=0.,atol=1e-12)
        np.testing.assert_allclose([a[3:],b[3:]],[observed[3:]]*2)
        self.assertGreater(np.linalg.norm(b[:3]-a[:3]),.013)
        observed[1] = .15
        self.assertIsNone(along_ray(observed,canonical,np.array([0.,0.,1.])))

    def test_validation_group_never_modifies_original_arm_file(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp)
            source,target = parent/"original.yaml",parent/"private.yaml"
            original = yaml.safe_dump({"/**":{"ros__parameters":{
                "robot_description_semantic":"<robot name='test'><group name='arm'/></robot>"}}})
            source.write_text(original)
            target.symlink_to(source)
            add_validation_group(target)
            self.assertEqual(source.read_text(),original)
            self.assertFalse(target.is_symlink())
            xml = yaml.safe_load(target.read_text())["/**"]["ros__parameters"]["robot_description_semantic"]
            found = ET.fromstring(xml).find(f"group[@name='{VALIDATION_GROUP}']")
            self.assertIsNotNone(found.find("group[@name='arm']"))
            self.assertEqual([j.attrib["name"] for j in found.findall("joint")],list(FINGERS))


if __name__=="__main__":
    unittest.main()
