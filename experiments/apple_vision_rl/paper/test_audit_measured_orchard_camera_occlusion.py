"""Locate geometric foliage occlusion separately from definitively opaque wood."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .audit_measured_orchard_camera_occlusion import rays
from .wood_visibility import WoodVisibility


class RecordedCameraRayTests(unittest.TestCase):
    def test_some_rays_in_field_and_separate_leaf_blocking(self):
        empty = WoodVisibility(np.empty((0,3,3)))
        leaf = WoodVisibility(np.array([[[.25,-.2,-.2],[.25, .2,-.2],[.25,0,.2]]]))
        markers = np.array([[.5,0.,0.],[.5,1.,0.],[-.5,0.,0.]])
        observed = rays(np.zeros(3),Rotation.identity(),markers,1.1,empty,leaf)
        self.assertEqual(observed,dict(in_view=1,wood_clear=1,opaque_canopy_clear=0))
        observed = rays(np.zeros(3),Rotation.identity(),markers,1.1,leaf,empty)
        self.assertEqual(observed,dict(in_view=1,wood_clear=0,opaque_canopy_clear=0))


if __name__ == "__main__":
    unittest.main()
