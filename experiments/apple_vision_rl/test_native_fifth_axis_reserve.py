import unittest
from types import SimpleNamespace

import numpy as np
import torch

from .continuous_chunk import HORIZON
from .train_native_fifth_axis_reserve import AXIS, correction_loss


class FifthAxisReserveTests(unittest.TestCase):
    def test_teacher_inward_beats_outward_with_same_other_axes(self):
        arm = SimpleNamespace(low=torch.full((6,),-2.1642),high=torch.full((6,),2.1642),rate=torch.full((6,),.05))
        measured = np.zeros((1,14))
        measured[0,8+AXIS] = 2.1262
        teacher = torch.zeros((1,HORIZON,7))
        teacher[:,:,AXIS] = -.25
        outward = teacher.clone()
        outward[:,:,AXIS] = .25
        outward.requires_grad_()
        loss = correction_loss(measured,outward,teacher.numpy(),arm,AXIS)
        good = correction_loss(measured,teacher,teacher.numpy(),arm,AXIS)
        loss.backward()
        self.assertGreater(float(loss.detach()),float(good))
        self.assertGreater(float(outward.grad[0,0,AXIS]),0.)
