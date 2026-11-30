import unittest
from types import SimpleNamespace

import numpy as np

try:
    import torch
except ImportError as error:
    raise unittest.SkipTest("Run smooth action loss tests in the local SmolVLA environment") from error

from .fit_continuous_contact_balance import curriculum_label, losses_on_clean
from .continuous_chunk import HORIZON


SECOND = 1_000_000_000
PHASES = [(s*SECOND, name) for s, name in enumerate(
    ("PREGRASP", "ADVANCE", "CLOSE", "DETACH", "RETREAT", "MOVE_TO_TRAY", "RELEASE", "STOW"), 1)]


def observation(t, current=.0175, target=.0175):
    a = np.zeros((HORIZON, 7))
    a[:, 6] = target
    return SimpleNamespace(stamp_ns=t, actions=a, measured=np.r_[np.zeros(7), current])


class ContactBalanceTest(unittest.TestCase):
    def test_does_not_teach_the_legacy_transfer_transition(self):
        for seconds in (2.5, 3.5, 4.0, 5.0):
            w = observation(round(seconds*SECOND))
            self.assertIsNone(curriculum_label(w, PHASES, {w.stamp_ns}))

    def test_real_future_closure_and_release_have_separate_training_roles(self):
        begin = observation(SECOND)
        self.assertEqual(curriculum_label(begin, PHASES, {SECOND}), "launch")
        self.assertEqual(curriculum_label(observation(2*SECOND, target=.003), PHASES, ()), "close")
        self.assertEqual(curriculum_label(observation(6*SECOND, current=.003), PHASES, ()), "open")
        self.assertEqual(curriculum_label(observation(8*SECOND), PHASES, ()), "return")

    def test_correct_flow_recovers_targets_at_nontrivial_timestep(self):
        target = torch.zeros((2, HORIZON, 7))
        target[..., 6] = .80
        noise = torch.randn_like(target)
        velocity = noise-target
        self.assertTrue(all(float(v) == 0. for v in losses_on_clean(velocity, target, noise, torch.tensor([.12, .83]))))

    def test_bad_jaw_and_cartesian_prefix_get_gradient(self):
        target, noise = torch.zeros((1, HORIZON, 7)), torch.zeros((1, HORIZON, 7))
        values = torch.zeros_like(target)
        values[..., 0] = .35
        values[..., 6] = 2.
        v = values.requires_grad_()
        terms = losses_on_clean(v, target, noise, torch.ones(1))
        self.assertTrue(all(float(t.detach()) > 0. for t in terms))
        sum(terms).backward()
        self.assertGreater(float(v.grad[..., 6].abs().sum()), 0.)


if __name__ == "__main__":
    unittest.main()
