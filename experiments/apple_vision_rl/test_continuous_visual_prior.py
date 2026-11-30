import numpy as np
import torch

from experiments.apple_vision_rl.continuous_goal_frame import express
from experiments.apple_vision_rl.continuous_visual_prior import NOISE_SCALE, VisualPrior, conditional_noise, trajectory_loss
from experiments.apple_vision_rl.fit_continuous_visual_prior import SCHEDULE, sample


def test_learned_source_distribution_uses_only_rgb_and_measured_state():
    torch.manual_seed(34)
    model = VisualPrior().eval()
    frames = torch.zeros((2, 2, 3, 256, 256))
    frames[1, 0, 0, 86:146, 90:150] = 1.
    state = torch.zeros((2, 13))
    mean, grip = model(frames, state)
    assert mean.shape == (2, 16, 7) and grip.shape == (2, 3)
    assert not torch.allclose(mean[0], mean[1])
    assert torch.all(mean.abs() <= 1.)
    noise = torch.ones((2, 16, 32))
    start = conditional_noise(mean, noise)
    torch.testing.assert_close(start[..., :7], mean.detach() + NOISE_SCALE)
    torch.testing.assert_close(start[..., 7:], noise[..., 7:])
    assert start.requires_grad is False


def test_cumulative_error_increases_when_model_does_not_recover_from_early_drift():
    truth = torch.zeros((1, 16, 7))
    accumulated = truth.clone()
    accumulated[0, :4, 1] = .15
    corrected = accumulated.clone()
    corrected[0, 1:4:2, 1] *= -1
    assert trajectory_loss(truth, truth) == 0.
    assert trajectory_loss(accumulated, truth) > trajectory_loss(corrected, truth)


def test_sampler_does_not_learn_a_single_lateral_direction_at_launch():
    cases = [dict(tree=i, goal=np.array([.5, side, .6]), groups={stage: [(stage,i)] for stage in SCHEDULE})
             for i, side in enumerate((.3, .35, .4, -.3))]
    selected = [goal[1] for rows in sample(cases, 80, 4) for _, goal, stage in rows if stage == "launch"]
    assert np.sum(np.asarray(selected) > 0.) == np.sum(np.asarray(selected) < 0.)


def test_target_frame_rotates_both_action_vectors_but_never_the_gripper():
    goals = np.array([[0., .2, .6], [0., -.2, .6]])
    actions = np.tile([.002, .003, .009, .04, .09, .06, .004], (2, 16, 1))
    encoded = express(actions, goals)
    np.testing.assert_allclose(encoded[:, 0, 0], [.003, -.003])
    np.testing.assert_allclose(encoded[:, 0, 3], [.09, -.09])
    np.testing.assert_array_equal(encoded[..., 6], actions[..., 6])
    np.testing.assert_allclose(express(encoded, goals, inverse=True), actions, atol=1.e-12)
