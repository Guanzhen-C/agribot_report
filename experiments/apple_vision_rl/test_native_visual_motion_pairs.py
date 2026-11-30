"""Preserve distinct source frames and check the direction of the visual action loss."""

import unittest

import numpy as np
import torch

from .build_actual_panorama_wrist_handoffs import verdict
from .build_native_shift_action_pairs import matched
from .continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_GAP_M
from .train_native_visual_motion_pairs import keep_open_loss, pair_terms


class NativeVisualMotionTests(unittest.TestCase):
    def test_match_is_one_to_one_and_demands_real_visual_support(self):
        s = np.zeros((2,14))
        first = np.array([[.014,0,0],[.025,0,0]])
        second = np.array([[0,.014,0],[0,.025,0]])
        pairs,stats = matched(s,s,first,second,np.array([True,False]),np.array([True,True]))
        self.assertEqual(len(pairs),1)
        self.assertEqual(pairs[0][0],0)
        self.assertEqual(stats["candidate_motion_pairs"],4)
        self.assertEqual(stats["two_visible_views"],2)

    def test_correct_image_dependent_direction_beats_ignoring_images(self):
        a = torch.tensor([[.005,0.,0.],[.01,0.,0.],[.015,0.,0.],[.02,0.,0.]])
        b = -a.clone()
        measured = torch.stack((a,b))
        target, desired, moves = pair_terms(measured,measured,measured.flip(0))
        self.assertAlmostEqual(float(target),0.)
        self.assertAlmostEqual(float(desired),0.)
        self.assertAlmostEqual(float(moves),1.)
        learned = measured.detach().clone().requires_grad_()
        _, ignored, moves = pair_terms(measured,learned,measured)
        self.assertGreater(float(ignored.detach()),0.)
        self.assertAlmostEqual(float(moves.detach()),0.)
        ignored.backward()
        self.assertTrue(bool(torch.isfinite(learned.grad).all()))
        self.assertLess(float(learned.grad[0,-1,0]),0.)
        self.assertGreater(float(learned.grad[1,-1,0]),0.)

    def test_camera_handoff_has_measured_open_aperture_and_an_after_view(self):
        start = np.zeros(8)
        start[7] = MAX_GAP_M
        after = start.copy()
        after[0] = .01
        target = np.array([.10,0.,0.])
        self.assertEqual(verdict(start,after,False,True,True,target),"measured_acquisition")
        self.assertEqual(verdict(start,after,True,True,True,target),"measured_hold_and_approach")
        self.assertIsNone(verdict(start,after,False,False,True,target))
        self.assertIsNone(verdict(start,after,False,True,False,target))
        after[7] = .1*MAX_GAP_M
        self.assertIsNone(verdict(start,after,False,True,True,target))

    def test_keep_open_only_pushes_aperture_in_the_executed_prefix(self):
        actions = torch.zeros((1,HORIZON,7),requires_grad=True)
        self.assertEqual(float(keep_open_loss(torch.ones_like(actions)).detach()),0.)
        keep_open_loss(actions).backward()
        self.assertTrue(bool((actions.grad[:,:EXECUTE_STEPS,6]<0.).all()))
        self.assertTrue(bool((actions.grad[..., :6]==0.).all()))
        self.assertTrue(bool((actions.grad[:,EXECUTE_STEPS:,6]==0.).all()))


if __name__ == "__main__":
    unittest.main()
