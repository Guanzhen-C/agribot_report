from types import SimpleNamespace
import unittest

import numpy as np
import torch

from .continuous_visual_pair import candidate_pairs, directional_contrast
from .fit_continuous_visual_pairs import tree_roles


def window(stamp, direction, x=0., orientation=(0.,0.,0.,1.)):
    actions = np.zeros((16,7))
    actions[:,0] = direction*.005
    return SimpleNamespace(stamp_ns=stamp, measured=np.r_[x,0.,.4,orientation,.016],actions=actions)


class VisualPairTest(unittest.TestCase):
    def test_replacement_fruit_cannot_share_a_tree_with_holdout_or_prior_test(self):
        roster = {"left":53,"right":260,"holdout":180,"alternate":43,"holdout_2":43}
        self.assertEqual(tree_roles(roster,("alternate","right"),"holdout",{22,214}),
                         ("alternate","right","holdout"))
        with self.assertRaises(ValueError):
            tree_roles(roster,("alternate","right"),"holdout_2",{22,214})
        with self.assertRaises(ValueError):
            tree_roles(roster,("alternate","right"),"holdout",{43,214})

    def test_mismatched_arm_states_are_not_called_visual_pairs(self):
        first, opposite = window(10,1), window(20,-1,orientation=(0.,0.,0.,-1.))
        self.assertEqual(candidate_pairs([first],[opposite]), [(first,opposite)])
        self.assertFalse(candidate_pairs([first],[window(30,1)]))
        self.assertFalse(candidate_pairs([first],[window(40,-1,x=.04)]))
        self.assertFalse(candidate_pairs([first],[window(50,-1,orientation=(1.,0.,0.,0.))]))


    def test_matched_noise_contrast_uses_the_correct_flow_sign_and_is_differentiable(self):
        targets = torch.zeros(2,16,7)
        targets[0,:,0],targets[1,:,0] = .2,-.2
        noise = torch.randn(1,16,7)
        exact = noise-targets
        self.assertLess(directional_contrast(exact,targets).item(),1.e-10)
        wrong = (noise+targets).requires_grad_()
        loss = directional_contrast(wrong,targets)
        loss.backward()
        self.assertGreater(loss.item(),0.)
        self.assertTrue(torch.isfinite(wrong.grad).all().item())
        self.assertGreater(torch.count_nonzero(wrong.grad).item(),0)
        with self.assertRaises(ValueError):
            directional_contrast(wrong[:1],targets[:1])
