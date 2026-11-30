import unittest

import numpy as np
import torch

from .build_wrist_reserve_demonstrations import inward_window
from .train_native_wrist_reserve import directed_wrist_loss


class WristTrainingTest(unittest.TestCase):
    def test_source_must_move_inwards_within_the_executed_prefix(self):
        self.assertTrue(inward_window(.98,[.978,.976,.973,.970],-1.,1.))
        self.assertTrue(inward_window(-.98,[-.978,-.976,-.973,-.970],-1.,1.))
        self.assertFalse(inward_window(.98,[.981,.976,.973,.970],-1.,1.))
        self.assertFalse(inward_window(.98,[.98]*4+[.85],-1.,1.))

    def test_penalty_has_the_correct_gradient_for_both_limit_directions(self):
        motor = torch.tensor([.95,-.95,.90])
        expert = torch.zeros(3,16,7)
        expert[0,:4,5] = -.15
        expert[1,:4,5] = .15
        estimate=(-expert).requires_grad_()
        penalty = directed_wrist_loss(motor,estimate,expert,-1.,1.)
        penalty.backward()
        self.assertGreater(penalty.detach().item(),0.)
        gradient = estimate.grad.numpy()
        self.assertTrue(np.all(gradient[0,:4,5]>0.))
        self.assertTrue(np.all(gradient[1,:4,5]<0.))
        self.assertFalse(np.any(gradient[2]))
        self.assertFalse(np.any(gradient[:,:,:5]))
        self.assertFalse(np.any(gradient[:,:,6]))
        self.assertEqual(float(directed_wrist_loss(motor,expert,expert,-1.,1.)),0.)
