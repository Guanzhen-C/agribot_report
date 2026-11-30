import unittest

import torch

from .train_native_pinch_axis_harvest import axis_scores,jaw_cost


class NativePinchAxisTest(unittest.TestCase):
    def test_jaw_is_undirected_and_tool_forward_is_directed(self):
        aligned=torch.eye(3)
        same_jaw_line=torch.diag(torch.tensor([-1.,-1.,1.]))
        facing_back=torch.diag(torch.tensor([1.,-1.,-1.]))
        target=torch.stack([aligned]*3)
        score,sign=axis_scores(torch.stack([aligned,same_jaw_line,facing_back]),target)
        torch.testing.assert_close(score,torch.ones(3))
        torch.testing.assert_close(sign,torch.tensor([1.,1.,-1.]))

    def test_open_and_closed_direction_gradient(self):
        target=torch.zeros(2,16,7)
        target[0,:,6]=1.
        target[1,:,6]=-.6
        wrong=target.flip(0).clone().requires_grad_(True)
        gap=torch.tensor([.0178,.0178])
        loss=jaw_cost(wrong,target,gap)
        loss.backward()
        self.assertLess(wrong.grad[0,0,6],0.)
        self.assertGreater(wrong.grad[1,0,6],0.)
        self.assertEqual(jaw_cost(target,target,gap).item(),0.)


if __name__=="__main__":
    unittest.main()
