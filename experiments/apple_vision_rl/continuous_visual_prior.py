"""Image- and proprioception-conditioned initial distribution for native SmolVLA flow."""

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from .continuous_chunk import ACTION_DIM, HORIZON, denormalize_actions, normalize_actions
from .continuous_joint_actor import JointStateSmolVLA
from .continuous_joint_observation import JOINT_INPUT_DIM, TCP_AND_JOINTS, encoded
from .continuous_smolvla import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS


NOISE_SCALE = .16
PRIOR_SCHEMA = "lite6-learned-rgb-goal-action-prior-v1"


class VisualPrior(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = nn.Sequential(nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.GroupNorm(4, 48), nn.SiLU(), nn.AdaptiveAvgPool2d((4, 4)))
        self.spatial = nn.Sequential(nn.Linear(2 * 48 * 16 + JOINT_INPUT_DIM, 192), nn.LayerNorm(192), nn.SiLU())
        self.goal = nn.Linear(192, 3)
        self.trajectory = nn.Sequential(nn.Linear(192 + 3, 192), nn.LayerNorm(192), nn.SiLU(),
                                        nn.Linear(192, HORIZON * ACTION_DIM), nn.Tanh())

    def forward(self, views, measured):
        images = F.interpolate(views.reshape(-1, 3, 256, 256), size=(80, 80), mode="bilinear", align_corners=False)
        if measured.shape != (len(views), JOINT_INPUT_DIM):
            raise ValueError("The image-conditioned action prior requires complete measured arm state")
        feature = self.spatial(torch.cat((self.vision(images).reshape(len(views), -1), measured), dim=-1))
        grip = self.goal(feature)
        return self.trajectory(torch.cat((feature, grip), dim=-1)).reshape(-1, HORIZON, ACTION_DIM), grip


def conditional_noise(mean, noise):
    if mean.shape[:2] != noise.shape[:2] or mean.shape[-1] != ACTION_DIM or noise.shape[-1] < ACTION_DIM:
        raise ValueError("Maintain the native SmolVLA action shape")
    return torch.cat((mean.detach() + NOISE_SCALE * noise[..., :ACTION_DIM], noise[..., ACTION_DIM:]), dim=-1)


def trajectory_loss(action, teacher):
    error = action - teacher
    # Train the entire action block and the cumulative first four commands that close the loop.
    xyz = error[..., :3].cumsum(1)
    rotation = error[..., 3:6].cumsum(1)
    return (F.smooth_l1_loss(error, torch.zeros_like(error), beta=.20)
            + .55 * F.smooth_l1_loss(xyz[:, :4], torch.zeros_like(xyz[:, :4]), beta=.15)
            + .25 * F.smooth_l1_loss(xyz[:, 3::4], torch.zeros_like(xyz[:, 3::4]), beta=.25)
            + .25 * F.smooth_l1_loss(rotation[:, :4], torch.zeros_like(rotation[:, :4]), beta=.20)
            + .25 * F.smooth_l1_loss(error[..., 6], torch.zeros_like(error[..., 6]), beta=.15))


class PriorSmolVLA(JointStateSmolVLA):
    def __init__(self, device, layout, mode):
        if mode != TCP_AND_JOINTS:
            raise ValueError("The learned prior only uses the dual-RGB measured-joint model")
        super().__init__(device, layout, mode)
        self.prior = VisualPrior().to(device)

    def load_reference(self, path):
        JointStateSmolVLA.restore(self, path)

    def observe(self, images, pose):
        views = torch.as_tensor(np.array(images, copy=True), device=self.actor.device, dtype=torch.float32) / 255.
        measured = torch.from_numpy(encoded(pose, self.layout, self.mode)).to(self.actor.device)
        return self.prior(views, measured)

    def training_loss(self, images, pose, prompts, labels, goal, visible, *, flow):
        mean, grip = self.observe(images, pose)
        teacher = torch.from_numpy(normalize_actions(labels)).to(self.actor.device)
        goal = torch.as_tensor(goal, device=self.actor.device, dtype=torch.float32)
        visible = torch.as_tensor(visible, device=self.actor.device, dtype=torch.bool)
        aux = F.smooth_l1_loss(grip[visible], goal[visible], beta=.05) if visible.any() else grip.sum()*0.
        prior_loss = trajectory_loss(mean, teacher) + 1.5 * aux
        if not flow:
            return prior_loss
        batch = self.batch(images, pose, prompts)
        batch[ACTION] = teacher
        policy, core = self.policy, self.policy.model
        actions = policy.prepare_action(batch)
        noise = conditional_noise(mean, core.sample_noise(actions.shape, actions.device))
        time = core.sample_time(len(images), actions.device)
        capture = []
        hook = core.action_out_proj.register_forward_hook(lambda _m, _x, y: capture.append(y))
        try:
            with self.actor.autocast():
                rgb, masks = policy.prepare_images(batch)
                loss = core(rgb, masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK],
                            policy.prepare_state(batch), actions, noise=noise, time=time)
        finally:
            hook.remove()
        if len(capture) != 1 or capture[0].shape != actions.shape:
            raise RuntimeError("Unable to verify the native action field")
        clean = teacher + time[:, None, None] * (noise[..., :ACTION_DIM] - teacher - capture[0][..., :ACTION_DIM].float())
        return prior_loss + loss[..., :ACTION_DIM].float().mean() + .55 * trajectory_loss(clean, teacher)

    @torch.no_grad()
    def predict(self, images, pose, instructions, *, generator=None):
        mean, _ = self.observe(images, pose)
        batch = self.batch(images, pose, instructions)
        raw = torch.randn((len(images), HORIZON, self.policy.config.max_action_dim), generator=generator)
        with self.actor.autocast():
            result = self.policy.predict_action_chunk(batch, noise=conditional_noise(mean, raw.to(mean)))
        result = result.float().cpu().numpy()
        if result.shape != (len(images), HORIZON, ACTION_DIM):
            raise RuntimeError("The learned initial distribution changed the native VLA action shape")
        return denormalize_actions(result)

    def weights(self):
        return dict(self.actor.weights) | {f"visual_prior.{k}": v for k, v in self.prior.state_dict().items()}

    def checkpoint(self, path):
        save_file({k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k, v in self.weights().items()},
                  path, metadata=super()._metadata() | {"prior": PRIOR_SCHEMA, "flow_noise_scale": str(NOISE_SCALE)})

    def restore(self, path):
        with safe_open(path, framework="pt") as source:
            if source.metadata() != (super()._metadata() | {"prior": PRIOR_SCHEMA, "flow_noise_scale": str(NOISE_SCALE)}):
                raise ValueError("Incorrect visual-prior flow checkpoint")
        values, target = load_file(path, device=str(self.actor.device)), self.weights()
        if values.keys() != target.keys():
            raise ValueError("Incomplete visual-prior flow checkpoint")
        with torch.no_grad():
            for k, v in values.items():
                target[k].copy_(v)
        self.prior.eval()
