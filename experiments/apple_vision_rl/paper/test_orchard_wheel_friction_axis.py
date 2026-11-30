"""Check the roll-invariant SDF change and its matched assignment."""

import math
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_wheel_friction_axis as study
from . import orchard_wheel_solver_check as solver


def model():
    sdf = ET.Element("sdf")
    world = ET.SubElement(sdf, "world")
    car = ET.SubElement(world, "model", name="hil_ackermann")
    for link in study.WHEELS:
        wheel = ET.SubElement(car, "link", name=link)
        solid = ET.SubElement(wheel, "collision", name="wheel_collision")
        ET.SubElement(solid, "pose").text = f"0 0 0 {math.pi/2} 0 0"
        ET.SubElement(ET.SubElement(solid, "geometry"), "cylinder")
        surf = ET.SubElement(ET.SubElement(solid, "surface"), "friction")
        ode = ET.SubElement(surf, "ode")
        for k, v in (("mu", "1.8"), ("mu2", "1.5"), ("fdir1", "1 0 0")):
            ET.SubElement(ode, k).text = v
        joint = ET.SubElement(car, "joint", type="revolute")
        ET.SubElement(joint, "child").text = link
        ET.SubElement(ET.SubElement(joint, "axis"), "xyz").text = "0 1 0"
    return sdf


class WheelFrameTests(unittest.TestCase):
    def test_axis_is_fixed_while_the_wheel_rolls(self):
        pose = Rotation.from_euler("x", math.pi/2)
        old = pose.apply([1., 0., 0.])
        new = pose.apply([0., 0., 1.])
        rolled = Rotation.from_euler("y", [0., math.pi/4, math.pi/2])
        np.testing.assert_allclose(rolled.apply(new), [[0., -1., 0.]]*3, atol=1e-12)
        self.assertGreater(np.ptp(rolled.apply(old)[:, 2]), .99)

    def test_no_change_to_cylinder_geometry_or_friction_magnitudes(self):
        legacy, axle = model(), model()
        verify = study.change(axle, "axle")
        self.assertEqual(len(verify["before"]), 4)
        for _, node in study.channels(axle):
            self.assertEqual(node.findtext("fdir1"), "0 0 1")
            mu, mu2 = node.find("mu"), node.find("mu2")
            self.assertEqual((mu.text, mu2.text), ("1.5", "1.8"))
            mu.text, mu2.text = mu2.text, mu.text
            node.find("fdir1").text = "1 0 0"
        self.assertEqual(ET.tostring(legacy), ET.tostring(axle))

    def test_requires_a_coaxial_wheel(self):
        wrong = model()
        wrong.find(".//joint/axis/xyz").text = "1 0 0"
        with self.assertRaises(ValueError):
            study.change(wrong, "axle")

    def test_ab_ba_matching_at_both_sites(self):
        tests = list(study.schedule())
        self.assertEqual(len(tests), 8)
        for site in study.PROBES:
            a = [r[2] for r in tests if r[:2] == (site, 1)]
            b = [r[2] for r in tests if r[:2] == (site, 2)]
            self.assertEqual(set(a), set(study.MODES))
            self.assertEqual(a, b[::-1])

    def test_solver_changes_only_one_physics_setting(self):
        root = ET.fromstring('<sdf><world><physics type="ode"><max_step_size>0.001</max_step_size>'
                             '<real_time_update_rate>1000</real_time_update_rate></physics></world></sdf>')
        original = ET.tostring(root)
        proof = solver.apply_iterations(root)
        self.assertEqual(proof, dict(before=50, after=150, step_seconds=.001))
        self.assertEqual(root.findtext(".//physics/ode/solver/iters"), "150")
        with self.assertRaises(ValueError):
            solver.apply_iterations(root)
        physics = root.find(".//physics")
        physics.remove(physics.find("ode"))
        self.assertEqual(ET.tostring(root), original)
