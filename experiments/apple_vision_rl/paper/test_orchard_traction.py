import unittest
import xml.etree.ElementTree as ET

from . import orchard_tangent_contact as tangent
from . import orchard_tire_contact as tire
from .orchard_wheel_friction_axis import channels
from .test_orchard_wheel_friction_axis import model


def private_world():
    root = model()
    world = root.find("world")
    ET.SubElement(ET.SubElement(world, "physics", type="ode"), "max_step_size").text = ".001"
    car = world.find("model")
    inertial = ET.SubElement(ET.SubElement(car, "link", name="base_link"), "inertial")
    ET.SubElement(inertial, "mass").text = "62.5"
    for s in car.findall("link/collision/surface"):
        p = ET.SubElement(ET.SubElement(s, "contact"), "ode")
        for k, v in (("kp", "1000000000"), ("kd", "1"), ("min_depth", "0.001")):
            ET.SubElement(p, k).text = v
    return root


def point(wheel, z, depth=.0002):
    return dict(wheel=wheel, force_on_tire_world_n=[0., 0., z], normal=[0., 0., 1.], depth_m=depth)


class TractionTest(unittest.TestCase):
    def test_tangent_probe_changes_only_the_direction(self):
        changed = private_world()
        tangent.change(changed, "terrain_tangent")
        self.assertEqual([ode.findtext("fdir1") for _, ode in channels(changed)], ["0 0 0"]*4)
        for _, ode in channels(changed):
            ode.find("fdir1").text = "1 0 0"
        self.assertEqual(ET.tostring(changed), ET.tostring(private_world()))

    def test_compliance_probe_preserves_stiffness_elsewhere(self):
        changed = private_world()
        p = tire.change(changed, "compliant")
        self.assertAlmostEqual(p["mass_kg"]*p["gravity_mps2"]/(4*p["kp"]), .006)
        for s in changed.findall(".//surface/contact/ode"):
            self.assertEqual(float(s.findtext("kp")), p["kp"])
            self.assertEqual(float(s.findtext("kd")), p["kd"])
            s.find("kp").text, s.find("kd").text = "1000000000", "1"
        self.assertEqual(ET.tostring(changed), ET.tostring(private_world()))

    def test_two_loaded_diagonals_are_not_four_contact_names(self):
        sample = dict(contacts=[point(0, 1.), point(1, 308.), point(2, 304.), point(3, 0.)])
        report = tire.summarize([sample]*50, 612.)
        self.assertEqual(report["median_support"], 2)
        self.assertEqual(report["all_four_fraction"], 0.)
        self.assertEqual(report["median_wheel_load_n"]["rear_left"], 304.)

    def test_contact_projection_retains_negative_observations(self):
        pts = [point(1, 200.), point(2, -5.), dict(force_on_tire_world_n=[10., 0., 20.], normal=[.6, 0., .8])]
        self.assertEqual(tangent.normal_projection(pts), [200., -5., 22.])

    def test_mismatched_frame_cannot_be_called_load_support(self):
        with self.assertRaisesRegex(ValueError, "account for"):
            tire.summarize([dict(contacts=[point(0, -600.)])], 612.)
