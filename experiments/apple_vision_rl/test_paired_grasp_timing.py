import unittest

import numpy as np
import torch

from .build_paired_grasp_timing import match
from .continuous_chunk import HORIZON,MAX_GAP_M
from .train_paired_grasp_timing import jaw_pair


class PairedGraspTimingTest(unittest.TestCase):
    def test_match_rejects_future_or_mismatched_jaw_and_covers_both_distances(self):
        time = np.array([4,2,1,5,2])*int(1e9)
        q = np.zeros((5,14))
        q[:,0] = [0., .05, .22, .03, .045]
        q[:,6] = 1.
        q[:,7] = [.017,.017,.017,.017,.009]
        chosen = match([0],[1,2,3,4],q,time)
        self.assertEqual([(p["kind"],p["earlier"]) for p in chosen],[("near",1),("far",2)])

    def test_early_closure_has_opposite_gradient_from_missing_the_real_contact(self):
        target = torch.zeros(2,HORIZON,7)
        target[0,:,6] = -.6
        target[1,:,6] = 1.
        wrong = target.flip([0]).detach().clone().requires_grad_(True)
        opening = torch.full((2,),MAX_GAP_M)
        cost = jaw_pair(wrong,target,opening)
        cost.backward()
        self.assertGreater(cost.detach().item(),1.)
        self.assertGreater(wrong.grad[0,:,6].sum().item(),0.)
        self.assertLess(wrong.grad[1,:,6].sum().item(),0.)
        self.assertEqual(wrong.grad[:,:,:6].abs().sum().item(),0.)
        self.assertEqual(jaw_pair(target,target,opening).item(),0.)
