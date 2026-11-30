import unittest

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from .build_visible_wrist_approach import metrics,movement_class
from .train_native_visual_approach import deficit,geometry


class NativeVisualApproachTest(unittest.TestCase):
    def test_differentiable_aim_matches_original_mounted_camera(self):
        position=np.array([[.1,-.2,.4],[-.2,.4,.3]])
        wrist=Rotation.from_euler("xyz",[[23.,45.,110.],[-87.,-3.,75.]],degrees=True)
        point=np.array([[.32,.2,.17],[.1,-.3,.2]])
        d,h,_=metrics(position,wrist,point)
        dist,angle=geometry(torch.tensor(position),torch.tensor(wrist.as_matrix()),torch.tensor(point))
        np.testing.assert_allclose(dist.numpy(),d,rtol=0,atol=1.e-12)
        np.testing.assert_allclose(angle.numpy(),h,rtol=0,atol=1.e-12)

    def test_realigned_opening_and_refinement_are_not_interchangeable(self):
        self.assertEqual(movement_class(.2,.6,False,.185,.64,False),"acquire")
        self.assertEqual(movement_class(.2,.6,False,.2,.609,True),"acquire")
        self.assertEqual(movement_class(.15,.91,True,.113,.9,True),"align")
        self.assertIsNone(movement_class(.24,.6,False,.30,.95,True))
        self.assertIsNone(movement_class(.15,.91,True,.125,.7,True))
        self.assertIsNone(movement_class(.16,.95,True,.19,.951,True))

    def test_backprop_corrects_opposite_motion_without_rewarding_extra_speed(self):
        prediction=torch.tensor([-.05,.04, .1],requires_grad=True)
        expected=torch.tensor([.05,.04,-.04])
        loss=deficit(prediction,expected,.1,.004)
        loss.backward()
        self.assertGreater(loss.item(),0.)
        self.assertLess(prediction.grad[0].item(),0.)
        self.assertTrue(torch.equal(prediction.grad[1:],torch.zeros(2)))
        self.assertEqual(deficit(expected,expected,.1,.004).item(),0.)


if __name__=="__main__":
    unittest.main()
