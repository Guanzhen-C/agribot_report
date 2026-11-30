import unittest

import numpy as np

from .orchard_overview_panorama import project


def frame(color):
    rgb = np.zeros((3,256,256),dtype=np.uint8)
    rgb[:,32:224] = np.asarray(color,dtype=np.uint8)[:,None,None]
    return rgb


class PanoramaProjectionTest(unittest.TestCase):
    def test_side_rays_extend_coverage_without_inventing_missing_pixels(self):
        centers = frame((12,22,32))
        left = frame((220,0,0))
        right = frame((0,0,200))
        legacy = project({"center":centers})
        full = project({"center":centers,"left":left,"right":right})
        self.assertEqual(full.shape,(3,256,256))
        self.assertGreater(np.count_nonzero(full.any(axis=0)),np.count_nonzero(legacy.any(axis=0)))
        self.assertTrue(np.all(legacy[:,:,0]==0))
        self.assertTrue(np.all(legacy[:,:,-1]==0))
        l = np.flatnonzero(np.any(full[0]==220,axis=0))
        r = np.flatnonzero(np.any(full[2]==200,axis=0))
        self.assertLess(float(np.median(l)),127.5)
        self.assertGreater(float(np.median(r)),127.5)

    def test_rejects_incomplete_live_sources_and_changed_resolution(self):
        image = frame((1,2,3))
        with self.assertRaises(ValueError):
            project({"center":image,"left":image})
        with self.assertRaises(ValueError):
            project({"center":image[:,:192]})


if __name__=="__main__":
    unittest.main()
