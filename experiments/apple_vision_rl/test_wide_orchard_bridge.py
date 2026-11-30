import math
import unittest

import numpy as np

from .build_wide_orchard_bridge import WIDE_FOV
from .paper.continuous_adapted_wide_live import qualified
from .train_wide_orchard_bridge import stock_to_wide, STOCK_FOV


class WideOrchardTest(unittest.TestCase):
    def test_calibrated_rays_do_not_create_color_outside_the_observed_region(self):
        img = np.zeros((3,256,256),dtype=np.uint8)
        img[:,32:224,:] = 127
        p = stock_to_wide(img)
        ratio = math.tan(STOCK_FOV/2.)/math.tan(WIDE_FOV/2.)
        self.assertEqual(np.count_nonzero(p[0]),round(ratio*256)*round(ratio*192))
        self.assertTrue(np.all(p[:,128,128]==127))
        self.assertTrue(np.all(p[:,:,:10]==0))
        with self.assertRaises(ValueError):
            stock_to_wide(img.astype(np.float32))

    def test_native_checkpoint_cannot_claim_a_wide_lens_without_training(self):
        self.assertFalse(qualified({}))
        self.assertFalse(qualified(dict(wide_action_updates=50,trained_wide_hfov_rad=STOCK_FOV)))
        self.assertTrue(qualified(dict(wide_action_updates=50,trained_wide_hfov_rad=WIDE_FOV)))
