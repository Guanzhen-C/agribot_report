import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import train_native_orthogonal_pinch_recovery as recovery
from .train_native_orthogonal_pinch_recovery import signed_axis_progress


class TestOrthogonalPinchLoss(unittest.TestCase):
    def test_learns_the_measured_rotation_direction(self):
        root = torch.tensor([[0.,1.,0.]])
        target = torch.tensor([[[.10,.995,0.],[.20,.980,0.]]])
        reverse = target.clone()
        reverse[:,:,0] *= -1.
        reverse.requires_grad_()
        exact,positive = signed_axis_progress(root,target,target)
        held,_ = signed_axis_progress(root,target,root[:,None].expand_as(target))
        wrong,negative = signed_axis_progress(root,target,reverse)
        self.assertEqual(float(exact),0.)
        self.assertAlmostEqual(float(positive),1.)
        self.assertGreater(float(held),float(exact))
        self.assertGreater(float(wrong.detach()),float(held))
        self.assertLess(float(negative.detach()),0.)
        wrong.backward()
        self.assertTrue(torch.isfinite(reverse.grad).all())
        self.assertTrue((reverse.grad[:,:,0]<0.).all())

    def test_no_motion_does_not_invent_direction(self):
        root = torch.tensor([[0.,1.,0.]])
        pose = root[:,None].expand(1,4,3)
        loss,progress = signed_axis_progress(root,pose,pose)
        self.assertEqual(float(loss),0.)
        self.assertEqual(float(progress),0.)

    def test_full_training_uses_the_same_wrapped_loss_and_writer(self):
        stock = recovery.full.base.bearing.curriculum.whole.baseline.pinch.full
        old_loss, old_save = stock.wrist_flow, stock.save
        args = SimpleNamespace()

        def see_hooks(received):
            self.assertIs(received,args)
            self.assertIsNot(stock.wrist_flow,old_loss)
            self.assertIsNot(stock.save,old_save)

        with patch.object(recovery,"bank",return_value=(None,None,None,None,{},{},[42,103],{})), \
                patch.object(recovery.full,"run",side_effect=see_hooks) as original:
            recovery.run(args)
            original.assert_called_once_with(args)
        self.assertIs(stock.wrist_flow,old_loss)
        self.assertIs(stock.save,old_save)
