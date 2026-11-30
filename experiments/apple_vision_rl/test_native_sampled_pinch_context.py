import unittest

import numpy as np
import torch

from .build_native_confirmed_grasp_hold import has_custody
from .continuous_chunk import EXECUTE_STEPS, HORIZON
from .train_native_sampled_pinch_context import aperture_match, pinch_terms


class PinchContextTests(unittest.TestCase):
    def test_good_responses_win_and_closed_empty_is_pushed_to_open(self):
        initial = torch.tensor([.004,.005])
        teacher = torch.stack((torch.linspace(.004,.014,EXECUTE_STEPS),torch.full((EXECUTE_STEPS,),.005)))
        proper,_ = pinch_terms(initial,teacher,teacher)
        both_still = initial[:,None].repeat(1,EXECUTE_STEPS).requires_grad_()
        retry,_ = pinch_terms(initial,both_still,teacher)
        retry.backward()
        self.assertEqual(float(proper),0.)
        self.assertGreater(float(retry.detach()),0.)
        self.assertLess(float(both_still.grad[0,-1]),0.)
        both_open = teacher.clone()
        both_open[1,-1] = .014
        both_open.requires_grad_()
        excessive,_ = pinch_terms(initial,both_open,teacher)
        excessive.backward()
        self.assertGreater(float(both_open.grad[1,-1]),0.)

    def test_same_tree_and_similar_actual_aperture_required(self):
        a,b = np.zeros((4,14)),np.zeros((4,14))
        a[:,7],b[:,7] = [.002,.003,.006,.007],[.001,.002,.007,.008]
        pools = {1:[0,1],2:[2,3]}
        self.assertEqual(set(aperture_match((None,a,None,pools),(None,b,None,pools))),{1,2})
        with self.assertRaisesRegex(ValueError,"witnessed"):
            aperture_match((None,a,None,pools),(None,b,None,{1:[0,1]}))

    def test_wide_empty_sample_is_not_called_matched(self):
        a,b = np.zeros((4,14)),np.zeros((4,14))
        a[:,7],b[:,7] = [.0075,.003,.006,.007],[.003,.0035,.007,.008]
        pools = {1:[0,1],2:[2,3]}
        matched = aperture_match((None,a,None,pools),(None,b,None,pools))
        self.assertEqual([i for i,_ in matched[1]],[1])

    def test_teacher_cannot_label_contact_or_release_inside_the_prefix(self):
        command = np.zeros((HORIZON,7))
        command[:,6] = -.6
        state = np.zeros(14)
        state[7] = .004
        row = dict(stage="carry",time_ns=500_000_000)
        self.assertTrue(has_custody(row,state,command,100_000_000,3_000_000_000))
        self.assertFalse(has_custody(row,state,command,490_000_000,3_000_000_000))
        self.assertFalse(has_custody(row,state,command,100_000_000,600_000_000))
        command[-1,6] = 1.
        self.assertFalse(has_custody(row,state,command,100_000_000,3_000_000_000))
