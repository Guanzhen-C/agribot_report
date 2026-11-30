import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .vision import Camera, Fruit, apples, reacquire, stem, track_stem


class VisionTest(unittest.TestCase):
    def setUp(self):
        self.camera = Camera(np.zeros(3), Rotation.identity(), math.radians(80))
        self.shape = 160, 240

    def test_detect_from_calibrated_red_surface(self):
        center = np.array([.45, .05, .02])
        row, col = np.indices(self.shape)
        direction = self.camera.points(row.ravel(), col.ravel(), np.ones(row.size), self.shape)
        z = direction @ center
        a = np.sum(direction**2, axis=1)
        disc = z*z - a * (center @ center - .032**2)
        depth = np.full(row.size, np.inf)
        hit = disc >= 0
        depth[hit] = (z[hit] - np.sqrt(disc[hit])) / a[hit]
        rgb = np.zeros((row.size, 3), np.uint8)
        rgb[hit] = [124, 28, 22]
        fruit, = list(apples(rgb.reshape(*self.shape, 3), depth.reshape(self.shape), self.camera))
        np.testing.assert_allclose(fruit.center, center, atol=.001)
        self.assertLess(abs(fruit.radius - .032), .001)
        self.assertEqual(list(apples(np.zeros((*self.shape, 3), np.uint8), depth.reshape(self.shape), self.camera)), [])

    def test_red_fruit_is_separated_from_touching_brown_bark(self):
        row, col = np.indices(self.shape)
        ray = self.camera.points(row.ravel(), col.ravel(), np.ones(row.size), self.shape)
        center = np.array([.45, .05, .02])
        z = ray @ center
        a = np.sum(ray**2, axis=1)
        disc = z*z - a * (center @ center - .032**2)
        hit = disc >= 0
        d = np.full(row.size, .49)
        d[hit] = (z[hit] - np.sqrt(disc[hit])) / a[hit]
        rgb = np.empty((row.size, 3), np.uint8)
        rgb[:] = [121, 67, 43]
        rgb[hit] = [136, 17, 22]
        fruit, = list(apples(rgb.reshape(*self.shape, 3), d.reshape(self.shape), self.camera, red_skin=True))
        np.testing.assert_allclose(fruit.center, center, atol=.001)

    def test_wrist_does_not_switch_to_an_ambiguous_neighbour(self):
        anchor = np.array([.4, .0, .1])
        a = Fruit(anchor + [0, .009, 0], .032, 60, .002)
        b = Fruit(anchor + [0, -.011, 0], .032, 60, .002)
        self.assertIsNone(reacquire([a, b], anchor))
        self.assertIs(reacquire([a], anchor), a)
        self.assertIsNone(reacquire([b], anchor + [.15, 0, 0]))

    def test_no_depth_means_no_stem(self):
        fruit = Fruit(np.array([.23, .0, .0]), .032, 100, .002)
        up = np.array([0., 0., 1.])
        empty = np.full(self.shape, np.inf)
        self.assertIsNone(stem(empty, self.camera, fruit, up))
        self.assertIsNone(track_stem(empty, self.camera, fruit.center, up))

    def test_fresh_thin_depth_support_reacquires_a_stem_without_rgb(self):
        d = np.full(self.shape, np.inf)
        d[70:90, 118:122] = .1782
        up = np.array([0., 0., 1.])
        anchor = np.array([.18, 0., 0.])
        p, _, count = track_stem(d, self.camera, anchor, up)
        np.testing.assert_allclose(p, anchor, atol=.0002)
        self.assertGreaterEqual(count, 60)


if __name__ == "__main__":
    unittest.main()
