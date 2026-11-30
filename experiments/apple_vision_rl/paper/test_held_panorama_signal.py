import unittest

import numpy as np

from .audit_held_panorama_signal import object_pixels, red_support


class HeldPanoramaSignalTests(unittest.TestCase):
    def test_sphere_intersection_uses_near_surface_and_refuses_look_away(self):
        hit,dist = object_pixels(np.asarray([[1.,0.,0.],[-1.,0.,0.],[0.,1.,0.]]),
                                 np.zeros(3),np.array([1.,0.,0.]),.1)
        self.assertEqual(hit.tolist(),[True,False,False])
        self.assertAlmostEqual(dist[0],.9)

    def test_background_saturated_red_does_not_count_as_target_evidence(self):
        im = np.zeros((3,2,2),dtype=np.uint8)
        im[:,0,1] = [120,20,10]
        im[:,1,0] = [240,240,240]
        mask = np.array([[False,False],[True,False]])
        result = red_support(im,mask,~mask)
        self.assertEqual(result["red_in_clear_projection"],0)
        self.assertEqual(result["red_in_local_ring"],1)
