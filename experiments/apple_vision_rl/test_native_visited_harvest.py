import unittest

import torch

from .train_native_visited_harvest import orientation_progress


class VisitedHarvestTest(unittest.TestCase):
    def test_rotation_reversal_has_corrective_gradient(self):
        start=torch.eye(3).repeat(3,1,1)
        goals=start.clone()
        goals[0,1,2]=-.3
        goals[1,1,2]=.3
        goals[2,1,2]=.015
        result=start.clone()
        result[0,1,2]=.2
        result[1,1,2]=.25
        result[2,1,2]=-.2
        result.requires_grad_(True)
        loss=orientation_progress(start,goals,result)
        loss.backward()
        self.assertGreater(loss.item(),0.)
        self.assertGreater(result.grad[0,1,2].item(),0.)
        self.assertTrue(torch.equal(result.grad[1:],torch.zeros_like(result.grad[1:])))

    def test_same_as_demonstration_requires_no_correction(self):
        base=torch.eye(3).repeat(1,1,1)
        action=base.clone()
        action[0,0,1]=.3
        self.assertEqual(orientation_progress(base,action,action).item(),0.)


if __name__=="__main__":
    unittest.main()
