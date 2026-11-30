from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from sim_feedback import ArmFeedback, BaseFeedback, feedback_veto, transit_veto

from ..orchard_data import PAPER_OVERVIEW_POSE
from .fruit_target import LITE6_SHOULDER, candidates
from .repark import STEPS_M, proposals, reacquire, short_drive_command
from .terminal_stop import beyond_egress_limit, bounded_brake, capture_egress
from .terrain_replay import HeightMesh, support
from .test_mobile_map import grid_file


class ReparkTest(unittest.TestCase):
    def test_direct_feedback_requires_fresh_current_leg_odom_and_valid_orientation(self):
        clock = 3_000_000_000
        pose = (1., 2., .3, 0., 0., 0., 1.)

        def sample(ns, received=10., orientation=pose):
            return BaseFeedback(ns, received, orientation, (.05, 0.))

        args = (clock, 10.2, 2_600_000_000, 2_850_000_000)
        self.assertIsNone(feedback_veto(sample(clock+70_000_000), *args))
        self.assertEqual(feedback_veto(sample(clock+80_000_000), *args), "ahead_of_clock")
        self.assertEqual(feedback_veto(sample(clock, 9.9), *args), "wall_stale")
        self.assertEqual(feedback_veto(sample(2_850_000_000), *args), "duplicate_or_out_of_order")
        self.assertEqual(feedback_veto(sample(2_500_000_000), *args), "before_leg")
        self.assertEqual(feedback_veto(sample(2_700_000_000), clock, 10.2, 2_600_000_000, 2_650_000_000), "simulation_stale")
        self.assertEqual(feedback_veto(sample(clock, orientation=(*pose[:3], 0., 0., 0., 0.)), *args), "invalid_pose")

    def test_direct_transit_guard_requires_fresh_complete_fold_and_finger_hold(self):
        reference = (0., .1, -.5, .25, 0., 0.)
        clock = 3_000_000_000
        sample = ArmFeedback(clock, 10., reference)
        self.assertIsNone(transit_veto(sample, (True, 10.), 10.4, clock, reference))
        for hold in (None, (False, 10.), (True, 9.8)):
            self.assertEqual(transit_veto(sample, hold, 10.4, clock, reference), "finger_hold_missing_or_stale")
        for stale in (None, ArmFeedback(clock, 9.8, reference), ArmFeedback(2_499_999_999, 10., reference),
                      ArmFeedback(3_100_000_001, 10., reference)):
            self.assertEqual(transit_veto(stale, (True, 10.), 10.4, clock, reference), "arm_feedback_missing_or_stale")
        for bad in (reference[:-1], (.026, *reference[1:]), (float("nan"), *reference[1:])):
            self.assertEqual(transit_veto(ArmFeedback(clock, 10., bad), (True, 10.), 10.4, clock, reference),
                             "arm_joint_deviation")

    def test_brake_can_request_stop_before_limit_without_accepting_moving_cargo(self):
        start, goal = [-1.65, 0., 0.], [0., 0., 0.]
        xy, twist = [-.022, .049], [.055, -.002]
        self.assertTrue(bounded_brake(xy, -.035, twist, goal, start))
        self.assertFalse(capture_egress(xy, -.035, twist, goal, start))
        self.assertTrue(capture_egress([-.012, .049], -.035, [.005, -.002], goal, start))
        self.assertFalse(bounded_brake([.045, .03], .01, [.12, 0.], goal, start))
        self.assertFalse(bounded_brake([-.022, .049], .12, twist, goal, start))
        self.assertFalse(bounded_brake([-.022, .049], -.035, [-.055, .002], goal, start))
        self.assertTrue(beyond_egress_limit([.048, 0.], goal, start))
        self.assertFalse(beyond_egress_limit([.048, 0.], goal, [.80, 0., 0.]))

    def test_wheel_support_interpolates_triangle_heights_without_assuming_level_ground(self):
        mesh = HeightMesh.make([[0., 0., 0.], [2., 0., .2], [2., 2., .6], [0., 2., .4]], [[0, 1, 2], [0, 2, 3]])
        self.assertAlmostEqual(mesh.height([.5, 1.5]), .35)
        offsets = np.array([[.3, .3], [.3, -.3], [-.3, .3], [-.3, -.3]])
        values = support(mesh, offsets, 1., 1., 0.)
        self.assertAlmostEqual(values["front_crossfall_rad"], np.arctan(.2))
        self.assertAlmostEqual(values["rise_rad"], np.arctan(.1))
        self.assertAlmostEqual(values["nonplanar_twist_rad"], 0.)
        with self.assertRaises(ValueError):
            mesh.height([2., 2.1])

    def test_short_drive_is_forward_and_cannot_turn_into_a_detour(self):
        start, target = [0., 0., 0.], [.28, 0., 0.]
        speed, turn = short_drive_command([.02, .01], .01, start, target)
        self.assertGreater(speed, 0.)
        self.assertLessEqual(speed, .10)
        self.assertLess(turn, 0.)
        self.assertLessEqual(abs(turn/speed), .60)
        self.assertIsNone(short_drive_command([.265, 0.], 0., start, target))
        for xy, yaw in (([.06, .05], 0.), ([.06, 0.], .11), ([-.05, 0.], 0.), ([.34, 0.], 0.)):
            with self.subTest(xy=xy, yaw=yaw), self.assertRaises(ValueError):
                short_drive_command(xy, yaw, start, target)

    def test_stations_are_forward_and_the_swept_strip_vetoes_unknown(self):
        base = [1., 1., .04, 0., 0., 0., 1.]
        pose = PAPER_OVERVIEW_POSE
        camera = [*pose[:3], *Rotation.from_euler("xyz", pose[3:]).as_quat()]
        hull = [[-.16, -.12], [.16, -.12], [.16, .12], [-.16, .12]]
        anchor = [1.73, 1.22, .66]
        with tempfile.TemporaryDirectory() as folder:
            pixels = Image.new("L", (30, 30), 254)
            pixels.putpixel((15, 19), 205)
            grid = grid_file(Path(folder) / "grid", pixels)
            rows = proposals(base, anchor, camera, 1.1, LITE6_SHOULDER, grid, hull)
        self.assertEqual({r["travel_m"] for r in rows}, set(STEPS_M))
        self.assertTrue(all(r["target"][0] > base[0] and r["target"][1:] == [1., 0.] for r in rows))
        self.assertTrue(any(r["map_clear"] and r["optically_plausible"] for r in rows))
        self.assertTrue(all(not r["map_clear"] for r in rows if r["travel_m"] >= .4))

    def test_reacquisition_uses_world_metric_identity_not_image_order(self):
        new = [.40, 0., .04, 0., 0., 0., 1.]
        locked = [.79, .24, .64]
        same = dict(center_in_base=[.40, .24, .60], coarse_reach=True, uv=[221, 103])
        unrelated = dict(center_in_base=[.45, .39, .67], coarse_reach=True, uv=[48, 120])
        near_copy = dict(center_in_base=[.411, .24, .60], coarse_reach=True, uv=[178, 86])
        self.assertEqual(reacquire(locked, [unrelated, same], new)[0], same)
        self.assertIsNone(reacquire(locked, [unrelated], new))
        self.assertIsNone(reacquire(locked, [same, near_copy], new))
        self.assertIsNone(reacquire(locked, [dict(same, coarse_reach=False), unrelated], new))

    def test_observer_range_does_not_extend_arm_range(self):
        probability = np.zeros((120, 160))
        probability[59:65, 76:82] = .9
        depth = np.full((240, 320), .62)
        camera = [0., 0., .63, 0., 0., 0., 1.]
        shoulder = [0., 0., .63]
        default, = candidates(probability, depth, camera, 1.1, shoulder, .5)
        distant, = candidates(probability, depth, camera, 1.1, shoulder, .5, far_shoulder=.76)
        self.assertFalse(default["coarse_reach"])
        self.assertTrue(distant["coarse_reach"])
        self.assertEqual(default["center_in_base"], distant["center_in_base"])
