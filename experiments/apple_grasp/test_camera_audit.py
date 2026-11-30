import math
import unittest

import numpy as np

from camera_audit import compare, project_sphere


class CameraAuditTest(unittest.TestCase):
    def test_discriminates_foreground_and_visible_surface(self):
        center = np.array([.8, 0., 0.])
        row, col, expected = project_sphere(center, .035, (240, 320), math.pi / 2)
        self.assertGreater(len(row), 100)
        self.assertLessEqual(expected.min(), .766)
        depth = np.full((240, 320), np.inf)
        rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
        depth[row, col] = expected
        depth[row[:8], col[:8]] -= .10
        rgb[row, col] = [80, 30, 24]
        scored = compare(rgb, depth, center, .035, math.pi / 2)
        self.assertEqual(scored["foreground"], 8)
        self.assertEqual(scored["depth_support"], len(row) - 8)
        self.assertEqual(scored["red_with_depth_support"], len(row) - 8)

    def test_target_outside_view_is_not_occluded(self):
        depth = np.full((240, 320), .4)
        rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
        scored = compare(rgb, depth, np.array([.6, 1.1, 0.]), .035, math.pi / 2)
        self.assertGreater(scored["projected_pixels"], 0)
        self.assertEqual(scored["in_frame"], 0)
        self.assertEqual(scored["foreground"], 0)


if __name__ == "__main__":
    unittest.main()
