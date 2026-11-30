import unittest
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from . import orchard_gripper_tolerance_audit as proof
from . import orchard_gripper_tolerance_cross as study


class GripperToleranceTests(unittest.TestCase):
    def test_render_contacts_and_planner_receive_one_common_pad_translation(self):
        world, robot = ET.Element("model"), ET.Element("robot")
        for i, name in enumerate(study.FINGERS):
            sdf = ET.SubElement(world, "link", name=name)
            ET.SubElement(robot, "link", name=name)
            for tag in ("collision", "visual"):
                pad = ET.SubElement(sdf, tag, name=f"stem_soft_pad_{tag}")
                ET.SubElement(pad, "pose").text = f"0 {(-1.) ** i * .0056} .018 0 0 0"
                ET.SubElement(ET.SubElement(ET.SubElement(pad, "geometry"), "box"), "size").text = ".018 .0112 .018"
            ET.SubElement(sdf, "sensor", name="contact")
        result = study.pads(world, robot, -.00033)
        for name in study.FINGERS:
            s = world.find(f"link[@name='{name}']")
            x = np.array(result[name]["original_pose"])
            x[1] -= .00033
            geom = [list(map(float, s.findtext(f"{k}/pose").split())) for k in ("collision", "visual")]
            box = robot.find(f"link[@name='{name}']/collision/origin")
            geom.append(list(map(float, (box.get("xyz") + " " + box.get("rpy")).split())))
            self.assertTrue(np.allclose(geom, x, atol=1e-10, rtol=0))
            self.assertIsNotNone(s.find("sensor[@name='contact']"))

    def test_trim_uses_local_geometry_and_does_not_rotate_the_tool(self):
        q = Rotation.from_euler("z", 90., degrees=True).as_quat().tolist()
        home = [1., 2., 3., *q]
        delta = .00018
        changed = study.shifted_terminal(home, delta)
        self.assertEqual(changed[3:], q)
        self.assertTrue(np.allclose(changed[:3], [1. - delta, 2., 3.], atol=1e-12, rtol=0))

    def test_only_native_closes_and_bilateral_contrast_can_invert_optical_rank(self):
        t = [0., 0., 0., 0., 0., 0., 1.]
        common = dict(tree=329, bias_m=.00033, mode="mobile", repeat=1, optical=True, native_ramp=True,
                      first=dict(tcp=t, base=t))
        low = common | dict(id="low", trim_m=.00006, optical_offset_m=.00027, contact=True, loaded=True)
        high = common | dict(id="high", trim_m=.00030, optical_offset_m=.000026, contact=False, loaded=False)
        pair, = proof.paired([low, high])
        self.assertTrue(pair["physical_contrast"])
        self.assertTrue(pair["optical_rank_missed"])
        self.assertEqual(pair["optical_preferred"], "high")
        pair, = proof.paired([low, high | dict(native_ramp=False)])
        self.assertFalse(pair["physical_contrast"])
        self.assertFalse(pair["optical_rank_missed"])
        pair, = proof.paired([low, high | dict(contact=None)])
        self.assertFalse(pair["physical_contrast"])

    def test_zero_checks_and_both_biases_remain_in_original_roster(self):
        rows = list(study.schedule())
        self.assertEqual(len(rows), 10)
        for tree in study.TREES:
            self.assertEqual({(b, t) for k, b, t in rows if k == tree},
                             {(0, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)})
