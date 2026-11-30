import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from .stationary_orchard_multiview import bracket, optical_contact, pose_at


class StationaryOrchardMultiviewTest(unittest.TestCase):
    def test_frame_pose_is_bracketed_and_interpolated_on_so3(self):
        before = np.r_[[1.,2.,3.],Rotation.identity().as_quat()]
        after = np.r_[[1.002,2.,3.],Rotation.from_euler("z",.01).as_quat()]
        self.assertIsNone(bracket([(100,before)],200))
        self.assertIsNone(bracket([(100,before),(1_000_000_000,after)],200))
        estimate = pose_at(bracket([(300,after),(100,before)],200),200)
        self.assertAlmostEqual(estimate[0],1.001)
        self.assertAlmostEqual(Rotation.from_quat(estimate[3:]).magnitude(),.005)

    def test_annotation_handles_old_and_current_base_frames(self):
        previous = np.r_[[1.,2.,0.],Rotation.from_euler("z",math.pi/2).as_quat()]
        current = np.r_[[1.,2.1,0.],Rotation.identity().as_quat()]
        ray = optical_contact([1.1,0.,0.],previous,current,np.zeros(6),math.pi/2)
        np.testing.assert_allclose(ray,[1.,0.,0.],atol=1.e-12)


if __name__=="__main__":
    unittest.main()
