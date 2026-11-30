import unittest

import numpy as np
import torch

from .continuous_chunk import HORIZON, MAX_GAP_M
from .project_verified_jaw_release import symmetric_total
from .train_grounded_trajectory import jaw_transition_indices, jaw_transition_loss


class VerifiedJawReleaseTest(unittest.TestCase):
    def test_symmetric_parameterization_preserves_all_observed_arm_and_gap_targets(self):
        trace = np.zeros((HORIZON,8))
        trace[:,:6] = np.linspace(0.,.2,HORIZON)[:,None]
        trace[:,6] = np.linspace(.001,.0089,HORIZON)
        trace[:,7] = np.linspace(.0017,.0089,HORIZON)
        result = symmetric_total(trace)
        np.testing.assert_array_equal(result[:,:6],trace[:,:6])
        np.testing.assert_array_equal(result[:,6:].sum(axis=1),trace[:,6:].sum(axis=1))
        np.testing.assert_array_equal(result[:,6],result[:,7])
        trace[3,7] = .0005
        with self.assertRaises(ValueError):
            symmetric_total(trace)

    def test_model_is_rewarded_for_both_real_jaw_transitions_not_stationary_clips(self):
        start = np.array([MAX_GAP_M,.003,.006],dtype=np.float32)
        g0 = torch.from_numpy(2.*start/MAX_GAP_M-1.)
        truth = torch.zeros(3,HORIZON,7)
        truth[:,:,6] = g0[:,None]
        truth[0,:,6] -= .6
        truth[1,:,6] += .6
        forecast = truth.clone()
        forecast[:,:,6] = g0[:,None]
        forecast.requires_grad_(True)
        loss = jaw_transition_loss(start,forecast,truth)
        loss.backward()
        self.assertGreater(forecast.grad[0,0,6].item(),0.)
        self.assertLess(forecast.grad[1,0,6].item(),0.)
        self.assertTrue((forecast.grad[2]==0.).all())
        self.assertEqual(jaw_transition_loss(start,truth,truth).item(),0.)
        p = np.zeros((3,14))
        p[:,7] = start
        np.testing.assert_array_equal(jaw_transition_indices(np.arange(3),truth.numpy(),p,-1),[0])
        np.testing.assert_array_equal(jaw_transition_indices(np.arange(3),truth.numpy(),p,1),[1])


if __name__=="__main__":
    unittest.main()
