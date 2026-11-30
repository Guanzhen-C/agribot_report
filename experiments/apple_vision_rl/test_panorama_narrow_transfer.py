import unittest

import numpy as np

from . import orchard_overview_panorama as optics
from .audit_panorama_narrow_transfer import direction, lookup, perspective, raster


class PanoramaNarrowTransferTest(unittest.TestCase):
    def test_crops_and_prediction_share_one_ray_transform(self):
        for yaw in optics.CAMERA_YAW.values():
            u,v = 107,153
            px = raster(direction(np.asarray(u),np.asarray(v),yaw))
            np.testing.assert_allclose(lookup(yaw)[:,v-32,u],px[::-1],atol=1.e-10)

    def test_new_view_contains_only_resampled_original_pixels(self):
        black = np.zeros((3,256,256),dtype=np.uint8)
        self.assertFalse(perspective(black,0.).any())
        pixel = np.full_like(black,100)
        crop = perspective(pixel,0.)
        self.assertFalse(crop[:,:32].any())
        self.assertFalse(crop[:,224:].any())
        np.testing.assert_array_equal(crop[:,128,128],pixel[:,0,0])
