import tempfile
import unittest
from pathlib import Path

from PIL import Image

from .joint_stations import footprint_rectangle, sampled_fruits, station_record
from .mobile_batch import is_unexpected
from .mobile_map import blocked_segment
from .terminal_stop import capture_egress
from .test_mobile_map import grid_file


class JointStationsTest(unittest.TestCase):
    def test_free_endpoints_do_not_imply_free_swept_path(self):
        with tempfile.TemporaryDirectory() as temp:
            image = Image.new("L", (50, 50), 254)
            image.putpixel((25, 25), 0)
            grid = grid_file(Path(temp) / "map", image)
            footprint = footprint_rectangle([[.2, .16], [-.16, -.16]])
            first, last = [1.5, 2.45, 0.], [3.5, 2.45, 0.]
            self.assertTrue(grid.covers_footprint(first, footprint))
            self.assertTrue(grid.covers_footprint(last, footprint))
            self.assertFalse(grid.covers_footprint([2.5, 2.45, 0.], footprint_rectangle(footprint, .02, 1., 1.)))
            blocked = blocked_segment(grid, [first, last], footprint)
            self.assertIsNotNone(blocked)
            self.assertLess(blocked[0], last[0])

    def test_tree_sampling_does_not_depend_on_order_or_holdout_labels(self):
        sites = [dict(site=f"s{tree}_{i}", tree=tree, socket_pose=[0., 0., .6+i*.02])
                 for tree in range(7) for i in range(3)]
        a, count = sampled_fruits(sites, {2}, 4, 814)
        b, _ = sampled_fruits(list(reversed(sites)), {2}, 4, 814)
        self.assertEqual(a, b)
        self.assertNotIn(2, [r["tree"] for r in a])
        self.assertEqual(count, 6)
        self.assertEqual(len({r["tree"] for r in a}), 4)

    def test_arm_only_selector_does_not_peek_at_route_clearance(self):
        target = dict(site="fruit", tree=1, split="train", socket_pose=[0., 0., .69])
        accepted = [dict(park=[i, 0., 0.], route_clear=(i >= 2)) for i in range(5)]
        record = station_record(target, accepted, 20, 2)
        self.assertEqual(record["probes"], {"arm_only": [0, 1], "joint": [2, 3]})
        self.assertEqual(record["sampled_forward_free"], 3)

    def test_safety_summary_ignores_only_expected_contacts(self):
        chassis = "hil_ackermann::base_link::vehicle_body_collision"
        wheel = "hil_ackermann::front_left_wheel_link::wheel_collision"
        ground, wood = [f"orchard_geometry::orchard_world_link::{name}_collision" for name in ("ground", "trunks")]
        self.assertTrue(is_unexpected([wood, chassis]))
        self.assertTrue(is_unexpected([chassis, ground]))
        self.assertFalse(is_unexpected([wheel, ground]))
        fruit = "harvest_apple_2::fruit::solid"
        self.assertFalse(is_unexpected([fruit, "hil_ackermann::base_link::cargo_floor_collision"]))

    def test_egress_capture_rejects_outside_pose_motion_and_invalid_data(self):
        target = [1.5, 0., 3.12]
        start = [0., 0., 0.]
        self.assertTrue(capture_egress([1.47, .02], -3.12, [.02, .03], target, start))
        self.assertFalse(capture_egress([1.47, .02], -3.12, [.06, .03], target, start))
        self.assertFalse(capture_egress([1.47, .02], 2.99, [.02, .03], target, start))
        self.assertFalse(capture_egress([1.43, .02], -3.12, [.02, .03], target, start))
        self.assertFalse(capture_egress([1.5, 0.], 3.12, [.01, .00], target, [1.3, 0.]))
        self.assertFalse(capture_egress([1.5, 0.], float("nan"), [.01, .00], target, start))
