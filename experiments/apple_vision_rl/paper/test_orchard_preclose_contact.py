"""Contract tests for the preterminal forecast and command alignment."""

import math
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
import torch

from parked_scene import JOINTS
from . import orchard_preclose_contact as policy
from . import orchard_preclose_contact_live as live
from .orchard_preclose_contact_study import fk, joint_chain, planned_command, rank_pair
from .orchard_preclose_contact_summary import ALL_PADS_FAILURE, contact_outcome


IDENTITY = [0., 0., 0., 0., 0., 0., 1.]


class ContactForecastTests(unittest.TestCase):
    def test_exact_log_window_and_command_type(self):
        def event(t, names=JOINTS):
            return dict(sim_time_ns=t, joint_names=names, positions=[[0.]*len(names)])

        rows = [(1, event(10)), (2, event(14, [*JOINTS, "jaw"])), (3, event(15)), (4, event(20))]
        number, selected = planned_command(rows, 10, 20)
        self.assertEqual((number, selected["sim_time_ns"]), (3, 15))
        with self.assertRaises(ValueError):
            planned_command([*rows, (5, event(16))], 10, 20)
        with self.assertRaises(ValueError):
            planned_command(rows, 15, 20)

    def test_fk_transports_fixed_tool_in_base(self):
        robot = ET.Element("robot")
        root = "base_link"
        for i, name in enumerate(JOINTS):
            joint = ET.SubElement(robot, "joint", name=name, type="revolute")
            link = f"arm_link_{i}"
            ET.SubElement(joint, "parent", link=root)
            ET.SubElement(joint, "child", link=link)
            ET.SubElement(joint, "axis", xyz="0 0 1")
            if i == 0:
                ET.SubElement(joint, "origin", xyz="0.2 0 0")
            root = link
        joint = ET.SubElement(robot, "joint", name="tool", type="fixed")
        ET.SubElement(joint, "parent", link=root)
        ET.SubElement(joint, "child", link="manipulator_tcp")
        ET.SubElement(joint, "origin", xyz="0.1 0 0")
        pose = fk(joint_chain(robot), JOINTS, [math.pi/2, 0., 0., 0., 0., 0.])
        np.testing.assert_allclose(pose, [.2, .1, 0., 0., 0., 2**-.5, 2**-.5], atol=1e-9)

    def test_distinct_original_frames_and_planned_action(self):
        early, middle = [
            dict(tcp=[0., 0., z, *IDENTITY[3:]], base=IDENTITY, stamp=t,
                 axis=[[-.01, 0., policy.prior.TCP[2]+.075-z], [.005, 0., policy.prior.TCP[2]+.075-z]])
            for z, t in ((0., 10), (.025, 20))]
        with (patch.object(policy.prior, "input_only", side_effect=lambda frame, _: frame),
              patch.object(policy.prior, "sensed", side_effect=lambda frame, _: frame),
              patch.object(policy.cylinder, "mapped", side_effect=lambda frames, *_: frames),
              patch.object(policy.cylinder, "samples", return_value=(np.empty((0, 3)), np.zeros(3))),
              patch.object(policy.cylinder, "solve", return_value=dict(valid=False))):
            aimed = [0., .0003, .075, *IDENTITY[3:]]
            given = policy.describe([early, middle], aimed, IDENTITY, .33, (None, 0., None))
            self.assertIsNotNone(given)
            self.assertAlmostEqual(given["surface_mm"], -.30)
            self.assertEqual(given["pad_mm"], .33)
            self.assertFalse(given["cylinder_supported"])
            self.assertIsNone(policy.describe([early, early], aimed, IDENTITY, .33, (None, 0., None)))

    def test_optical_veto_is_not_a_physical_negative(self):
        row = dict(optical_mm=None, physical_mm=.12, allowance_mm=.50, contact=True)
        self.assertEqual(policy.targets(row, "contact"), (.12, True, .50))
        self.assertEqual(policy.targets(row, "optical"), (None, False, .40))

    def test_predict_only_needs_pre_action_features(self):
        fit = (policy.Endpoint().eval(), torch.zeros(len(policy.FEATURES)), torch.ones(len(policy.FEATURES)))
        early = dict(features=dict(x=[0.]*len(policy.FEATURES), cylinder_mm=.30, pad_mm=.25))
        a = policy.predict([early], fit, "contact")
        b = policy.predict([early | dict(contact=False, optical_mm=-2., physical_mm=8.)], fit, "contact")
        self.assertEqual(a, b)
        optical = policy.predict([early], fit, "optical", calibrated=True)
        self.assertEqual(a, optical)
        self.assertAlmostEqual(a[0]["center_mm"], .05)

    def test_no_fallback_when_shared_frame_missing_or_scores_tied(self):
        p = dict(trim_menu_m=[-.0002, .0002], bias_m=0., policy="calibrated_cylinder")
        with patch.object(policy, "describe", side_effect=[dict(cylinder_mm=0., pad_mm=0.), None]):
            candidates, choice = live.rank(p, [None, None], IDENTITY, IDENTITY, None, ({}, .1))
        self.assertIsNone(choice)
        self.assertEqual([r["trim_m"] for r in candidates], p["trim_menu_m"])
        with patch.object(policy, "describe", return_value=dict(cylinder_mm=0., pad_mm=0.)):
            _, choice = live.rank(p, [None, None], IDENTITY, IDENTITY, None, ({}, .1))
        self.assertIsNone(choice)
        self.assertEqual(rank_pair([dict(key="a"), dict(key="b")], {"m": [.5, .5]}),
                         {"m": {"outcome": "tie"}})

    def test_only_an_actuated_native_timeout_is_a_negative_contact_label(self):
        row = dict(contact=None, model="apple")
        failure = dict(event="failed", sim_time=5., error=ALL_PADS_FAILURE)
        self.assertIsNone(contact_outcome(row, [failure]))
        ramp = dict(event="native_anchor_ramp_issued", sim_time=3.)
        self.assertIs(contact_outcome(row | dict(native_ramp=True), [ramp, failure]), False)
        wrong_order = failure | dict(sim_time=2.)
        self.assertIsNone(contact_outcome(row | dict(native_ramp=True), [ramp, wrong_order]))
