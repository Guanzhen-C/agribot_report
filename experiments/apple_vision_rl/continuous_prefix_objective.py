"""Constrain the actually executed Cartesian prefix without changing SmolVLA inference."""

import torch
import torch.nn.functional as F

from .continuous_chunk import ACTION_DIM, EXECUTE_STEPS, MAX_STEP_M, normalize_actions


PREFIX_WEIGHT = .70
HOLD_WEIGHT = .70
HOLD_DISTANCE_M = .004
HUBER_DELTA = .15


def executed_prefix_loss(velocity, teacher, noise, t):
    """Measure signed clean-action residuals along the first four relative translations."""
    if (velocity.shape != teacher.shape or teacher.shape != noise.shape or teacher.ndim != 3
            or teacher.shape[-1] != ACTION_DIM or teacher.shape[1] < EXECUTE_STEPS
            or t.shape != (teacher.shape[0],)):
        raise ValueError("Expected matched velocity, noise and seven-axis action chunks")
    # SmolVLA uses x_t = t * noise + (1 - t) * teacher, with velocity target noise - teacher.
    error = t[:, None, None] * (noise - teacher - velocity)
    error = torch.cumsum(error[:, :EXECUTE_STEPS, :3], dim=1)
    loss = F.huber_loss(error, torch.zeros_like(error), reduction="none", delta=HUBER_DELTA)
    loss = loss.mean(dim=(1, 2))
    travel = torch.linalg.vector_norm(teacher[:, :EXECUTE_STEPS, :3], dim=2).sum(dim=1)
    hold = travel <= HOLD_DISTANCE_M/MAX_STEP_M
    hold_loss = (loss * hold).sum() / hold.sum().clamp_min(1)
    return loss.mean(), hold_loss


def loss_with_prefix(model, images, measured, instructions, target):
    """Read the signed field of the pinned native action head during its usual forward pass."""
    from .continuous_smolvla import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    data = model.batch(images, measured, instructions)
    data[ACTION] = torch.from_numpy(normalize_actions(target)).to(model.actor.device)
    actor = model.policy
    core = actor.model
    actions = actor.prepare_action(data)
    noise = core.sample_noise(actions.shape, actions.device)
    time = core.sample_time(len(images), actions.device)
    captured = []
    hook = core.action_out_proj.register_forward_hook(lambda _mod, _inp, value: captured.append(value))
    try:
        with model.actor.autocast():
            camera, camera_mask = actor.prepare_images(data)
            standard = core(camera, camera_mask, data[OBS_LANGUAGE_TOKENS], data[OBS_LANGUAGE_ATTENTION_MASK],
                            actor.prepare_state(data), actions, noise=noise, time=time)
    finally:
        hook.remove()
    if len(captured) != 1 or captured[0].shape != actions.shape or standard.shape != actions.shape:
        raise RuntimeError("Pinned SmolVLA forward did not expose exactly one native flow prediction")
    dims = slice(0, ACTION_DIM)
    flow = standard[..., dims].float().mean()
    early, still = executed_prefix_loss(captured[0][..., dims].float(), actions[..., dims], noise[..., dims], time)
    return flow + PREFIX_WEIGHT*early + HOLD_WEIGHT*still, (flow, early, still)
