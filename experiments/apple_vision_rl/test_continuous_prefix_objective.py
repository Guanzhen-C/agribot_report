import unittest

try:
    import torch
except ImportError as error:
    raise unittest.SkipTest("Run objective tests with the dedicated SmolVLA Python environment") from error

from experiments.apple_vision_rl.continuous_prefix_objective import executed_prefix_loss


class PrefixObjectiveTest(unittest.TestCase):
    def test_equal_per_step_errors_can_have_different_executed_drift(self):
        expert = torch.zeros((1, 16, 7))
        velocity = torch.zeros_like(expert)
        velocity[:, :4, 0] = .10
        coherent, held = executed_prefix_loss(velocity, expert, expert, torch.ones(1))
        velocity[:, 1:4:2, 0] *= -1
        alternating, alternating_hold = executed_prefix_loss(velocity, expert, expert, torch.ones(1))
        self.assertGreater(coherent, alternating)
        self.assertEqual(coherent.item(), held.item())
        self.assertEqual(alternating.item(), alternating_hold.item())

    def test_stationary_loss_uses_true_path_not_just_the_net_translation(self):
        expert = torch.zeros((1, 16, 7))
        expert[:, :4, 0] = torch.tensor([.20, -.20, .20, -.20])
        err, hold = executed_prefix_loss(torch.zeros_like(expert), expert, torch.zeros_like(expert), torch.ones(1))
        self.assertGreater(err, 0.)
        self.assertEqual(hold.item(), 0.)

    def test_field_recovers_clean_actions_and_does_not_pull_future_steps(self):
        expert = torch.rand((2, 16, 7))
        noise = torch.randn_like(expert)
        field = (noise - expert).detach().requires_grad_(True)
        field_noisy = field + torch.tensor([[[.1]]])
        err, _ = executed_prefix_loss(field_noisy, expert, noise, torch.tensor([.25, .9]))
        err.backward()
        self.assertGreater(field.grad[:, :4, :3].abs().sum(), 0.)
        self.assertEqual(field.grad[:, 4:, :].abs().sum().item(), 0.)
        self.assertEqual(field.grad[:, :, 3:].abs().sum().item(), 0.)
        exact, _ = executed_prefix_loss(field, expert, noise, torch.tensor([.25, .9]))
        self.assertEqual(exact.item(), 0.)
