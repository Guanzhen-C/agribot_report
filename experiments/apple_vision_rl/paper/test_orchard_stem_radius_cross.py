from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

from . import orchard_stem_radius_audit as audit
from . import orchard_stem_radius_cross as cross
from . import orchard_radius_holdout as holdout


class RadiusCrossTests(unittest.TestCase):
    def test_balanced_registered_offsets_share_the_same_order_at_each_station(self):
        reference = dict(jobs=[dict(id="target", tree=412, park=[2., 3., .5])])
        jobs = cross.jobs_from(reference)
        self.assertEqual(jobs, cross.jobs_from(reference))
        self.assertEqual({r["radius_mm"] for r in jobs}, set(cross.RADII_MM))
        self.assertEqual(len({r["id"] for r in jobs}), 2)
        self.assertEqual(jobs[0]["probes"], jobs[1]["probes"])
        self.assertEqual({r["lateral_mm"] for r in jobs[0]["probes"]}, set(cross.OFFSETS_MM))
        self.assertEqual(jobs[1]["park"], reference["jobs"][0]["park"])

    def test_only_target_stem_visual_and_collision_radius_change(self):
        root = ET.Element("sdf")
        world = ET.SubElement(root, "world")
        for name in ("target", "other"):
            link = ET.SubElement(ET.SubElement(world, "model", name=name), "link", name="fruit")
            for node, tag in (("visual", "scanned_stem"), ("collision", "grasp_stem")):
                geom = ET.SubElement(ET.SubElement(link, node, name=tag), "geometry")
                cylinder = ET.SubElement(geom, "cylinder")
                ET.SubElement(cylinder, "radius").text = ".0018"
                ET.SubElement(cylinder, "length").text = ".033"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "world.sdf"
            ET.ElementTree(root).write(path)
            cross.mutate_world(path, "target", 2.05)
            new = ET.parse(path).getroot()
        new_values = [float(x.text) for x in new.findall(".//radius")]
        self.assertEqual(new_values, [.00205, .00205, .0018, .0018])
        self.assertEqual([x.text for x in new.findall(".//length")], [".033"] * 4)

    def test_audit_will_not_relabel_a_shape_using_the_nominal_corridor(self):
        rows = dict(rows=[dict(station="a", status="usable", physical_capture_limit_mm=.5)])
        with self.assertRaises(ValueError):
            audit.rows_by_allowance(rows, {"a": .25})
        self.assertEqual(audit.rows_by_allowance(rows, {"a": .5}), {.5: rows["rows"]})

    def test_declared_radius_does_not_need_true_closure_offset_or_optical_refit(self):
        empty = dict(options={})
        fixed = holdout.score_from_radius(None, .48, (0., .08))
        prior = holdout.given_option(empty, 1.55, .48)
        self.assertEqual(prior["center_mm"], .48)
        small = holdout.score_from_radius(prior, .48, (0., .08))
        wide = holdout.score_from_radius(holdout.given_option(empty, 2.05, .48), .48, (0., .08))
        self.assertLess(small, .01)
        self.assertGreater(fixed, .50)
        self.assertGreater(wide, .99)
