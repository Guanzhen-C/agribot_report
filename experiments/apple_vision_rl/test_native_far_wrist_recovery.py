import unittest

import numpy as np
import torch

from .export_far_wrist_recovery import separation
from .train_native_far_wrist_recovery import recovery_progress


class FarWristRecoveryTest(unittest.TestCase):
    def test_rear_hemisphere_is_not_a_front_camera_target(self):
        self.assertEqual(separation(np.array([1.,0.,0.])),0.)
        self.assertEqual(separation(np.array([0.,1.,0.])),90.)
        self.assertEqual(separation(np.array([-1.,0.,0.])),180.)

    def test_signed_motion_rewards_both_real_turn_directions(self):
        initial = torch.tensor([[-.6,.8,0.],[-.6,-.8,0.]])
        measured = torch.tensor([[-.5,.86,.08],[-.5,-.86,-.08]])
        reverse = (2.*initial-measured).requires_grad_()
        exact,fraction = recovery_progress(initial,measured,measured)
        still,_ = recovery_progress(initial,measured,initial)
        wrong,reversed_fraction = recovery_progress(initial,measured,reverse)
        self.assertEqual(float(exact),0.)
        torch.testing.assert_close(fraction,torch.ones(2))
        torch.testing.assert_close(reversed_fraction,-torch.ones(2))
        self.assertGreater(float(wrong.detach()),float(still))
        wrong.backward()
        self.assertTrue(reverse.grad.isfinite().all())
        self.assertTrue((reverse.grad[:,0]<0.).all())
