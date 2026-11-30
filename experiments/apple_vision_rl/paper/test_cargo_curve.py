import math
import unittest

import numpy as np

from .cargo_curve import CargoCurve, MAX_VX, MIN_VX, braking_arc, corridor_distances, preview_arc
from .terminal_stop import capture_egress


class CargoCurveTest(unittest.TestCase):
    def test_interpolates_pose_and_bounds_the_reference_curvature(self):
        start, goal = [-1.66, -.038, .11], [0., 0., 0.]
        curve = CargoCurve.from_poses(start, goal, 1.3)
        np.testing.assert_allclose(curve.at(0.), start, atol=1e-9)
        np.testing.assert_allclose(curve.at(curve.length), goal, atol=1e-9)
        self.assertGreater(len(curve.samples()), 40)
        for along in np.linspace(0., curve.length, 100):
            y, slope, second = curve.jet(along)
            self.assertLessEqual(abs(second)/(1.+slope*slope)**1.5, 1./1.3)

    def test_never_starts_a_sharp_or_backwards_reference(self):
        for start in ([1., 0., 0.], [-1.6, 0., .30], [-1.5, .22, 0.], [-.2, 0., 0.]):
            with self.assertRaises(ValueError):
                CargoCurve.from_poses(start, [0., 0., 0.], 1.3)

    def test_preview_keeps_the_vehicle_kinematic_sign_and_radius(self):
        left, straight = preview_arc([2., 3.], 0., .06, .03), preview_arc([2., 3.], 0., .06, 0.)
        self.assertGreater(left[-1][1], 3.)
        self.assertAlmostEqual(straight[-1][1], 3.)
        self.assertAlmostEqual(straight[-1][0], 2.12)
        np.testing.assert_allclose(corridor_distances([[.6, .02, 0.], [1.2, 0., 0.]], [[0., 0.], [0., 0.], [1., 0.]]), [.02, .2])

    def test_forward_spatial_feedback_reaches_the_existing_gate_with_a_heading_bias(self):
        goal = [0., 0., 0.]
        for start in ([-1.73, .035, -.055], [-1.63, -.044, .082], [-1.6, -.025, -.02]):
            with self.subTest(start=start):
                curve = CargoCurve.from_poses(start, goal, 1.3)
                x, y, yaw = start
                twist = (0., 0.)
                for _ in range(500):
                    command = curve.command((x, y), yaw, twist)
                    if command is None:
                        break
                    vx, wz = command
                    self.assertLessEqual(MIN_VX, vx)
                    self.assertLessEqual(vx, MAX_VX)
                    self.assertLessEqual(abs(wz/vx), 1./1.3)
                    twist = (vx, wz+.06*vx)
                    dt = .08
                    y += math.sin(yaw+.5*dt*twist[1])*vx*dt
                    x += math.cos(yaw+.5*dt*twist[1])*vx*dt
                    yaw += twist[1]*dt
                else:
                    self.fail("No conservative stop in the simple kinematic smoke test")
                self.assertTrue(capture_egress((x, y), yaw, (0., 0.), goal, start))

    def test_wrong_heading_cannot_pass_near_the_stop(self):
        curve = CargoCurve.from_poses([-1.61, 0., 0.], [0., 0., 0.], 1.3)
        self.assertIsNotNone(curve.command((-.01, .01), .12, (.01, 0.)))
        with self.assertRaises(ValueError):
            curve.command((.065, 0.), .12, (.01, 0.))

    def test_brake_envelope_is_shorter_but_keeps_the_same_turning_arc(self):
        a = braking_arc([1., 2.], 0., .04, -.004)
        self.assertGreater(a[-1][0], 1.006)
        self.assertLess(a[-1][0], 1.008)
        self.assertLess(a[-1][1], 2.)
        self.assertLess(a[-1][2], 0.)
        self.assertEqual(braking_arc([1., 2.], .1, 0., 0.)[0], [1., 2., .1])
