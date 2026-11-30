import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .arrival_error import apply_residual, factorized, residual
from .terrain_arrival import predicted_pose, support_plane
from .terrain_replay import HeightMesh


def pose(x, y, z, roll, pitch, yaw):
    return [x, y, z, *Rotation.from_euler("xyz", (roll, pitch, yaw)).as_quat()]


class ArrivalErrorTest(unittest.TestCase):
    def test_rotates_translation_to_command_frame_and_wraps_yaw(self):
        start = pose(1., 2., .1, -.1, .05, math.pi-.01)
        start_east = pose(1., 2., .1, -.1, .05, math.pi)
        actual = pose(1.02, 1.97, .12, -.02, .02, -math.pi+.04)
        np.testing.assert_allclose(residual(start_east, actual), [-.02, .03, .02, .08, -.03, .04], atol=1e-6)
        diff = residual(start, actual)
        self.assertAlmostEqual(diff[-1], .05)
        reconstructed = apply_residual(start, diff)
        np.testing.assert_allclose(reconstructed[:3], actual[:3])
        self.assertAlmostEqual(abs(np.dot(reconstructed[3:], actual[3:])), 1.)

    def test_factorized_poses_only_move_the_named_dimensions(self):
        nominal = pose(10., 20., .1, -.1, .05, 2.)
        change = [-.015, .005, .004, .01, -.02, -.035]
        recovered = factorized(nominal, apply_residual(nominal, change))
        np.testing.assert_allclose(residual(nominal, recovered["planar_only"]),
                                   [-.015, .005, 0., 0., 0., -.035], atol=1e-6)
        np.testing.assert_allclose(residual(nominal, recovered["tilt_height_only"]),
                                   [0., 0., .004, .01, -.02, 0.], atol=1e-6)

    def test_rejects_corrupt_pose_or_nonfinite_error(self):
        valid = pose(0., 0., .1, 0., 0., 0.)
        with self.assertRaises(ValueError):
            residual(valid, [0.]*7)
        with self.assertRaises(ValueError):
            apply_residual(valid, [float("nan")]*6)

    def test_support_plane_transports_height_without_erasing_initial_orientation(self):
        mesh = HeightMesh.make([[0., 0., 0.], [2., 0., .2], [0., 2., 0.], [2., 2., .2]], [[0, 1, 2], [1, 2, 3]])
        offsets = np.array([[.3, .2], [.3, -.2], [-.2, .2], [-.2, -.2]])
        np.testing.assert_allclose(support_plane(mesh, offsets, 1., 1., 0.), [.10, 0., -math.atan(.1)], atol=1e-6)
        initial = pose(.7, 1., .15, -.075, .12, 0.)
        target = pose(1.2, 1., .15, -.075, .12, 0.)
        predicted = predicted_pose(mesh, offsets, initial, target, (-.02, 0., 0.))
        np.testing.assert_allclose(residual(target, predicted), [-.02, 0., .048, 0., 0., 0.], atol=1e-6)
