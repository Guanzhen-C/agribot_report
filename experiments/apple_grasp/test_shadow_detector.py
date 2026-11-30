import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from camera_audit import project_sphere
from shadow_detector import find_shadow_fruit, saturated_red


class ShadowDetectorTest(unittest.TestCase):
    def setUp(self):
        self.hfov = math.radians(100)
        self.depth = np.full((480, 640), 1.35)
        self.rgb = np.full((*self.depth.shape, 3), 160, dtype=np.uint8)

    def detect(self):
        return list(find_shadow_fruit(self.rgb, self.depth, np.zeros(3), Rotation.identity(), self.hfov))

    def test_saturated_red_ignores_bark_black_and_white(self):
        rgb = np.array([[[105, 5, 14], [150, 83, 52], [0, 0, 0], [242, 238, 230]]], dtype=np.uint8)
        after = saturated_red(rgb)
        np.testing.assert_array_equal(after[0, 0], rgb[0, 0])
        self.assertFalse(after[0, 1:].any())

    def test_dark_sphere_with_a_small_red_patch(self):
        center = np.array([.72, -.10, .04])
        row, col, depths = project_sphere(center, .035, self.depth.shape, self.hfov)
        self.depth[row, col] = depths
        self.rgb[row, col] = 0
        lit = row < np.quantile(row, .20)
        self.rgb[row[lit], col[lit]] = [14, 2, 3]
        fruit, = self.detect()
        np.testing.assert_allclose(fruit.center, center, atol=.004)

    def test_flat_dark_patch_with_the_same_color_is_rejected(self):
        self.depth[235:267, 300:332] = .72
        self.rgb[235:267, 300:332] = 0
        self.rgb[235:242, 300:332] = [14, 2, 3]
        self.assertEqual(self.detect(), [])

    def test_no_color_in_black_patch_does_not_guess_fruit(self):
        self.depth[235:267, 300:332] = .72
        self.rgb[235:267, 300:332] = 0
        self.assertEqual(self.detect(), [])


if __name__ == "__main__":
    unittest.main()
