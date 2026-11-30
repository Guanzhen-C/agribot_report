"""Learn VLA motion in an image-derived target frame, with no pose commands from perception."""

from copy import deepcopy

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from .continuous_joint_actor import OBS_STATE, FeatureType, PolicyFeature
from .continuous_joint_observation import encoded
from .continuous_visual_prior import NOISE_SCALE, PriorSmolVLA


GOAL_FRAME = "lite6-learned-target-frame-flow-v1"


def express(values, grip, *, inverse=False):
    """Rotate xy components (whether linear or angular) around arm-base Z."""
    result = np.asarray(values, dtype=np.float64).copy()
    grip = np.asarray(grip)
    if grip.shape != (len(result), 3) or result.ndim != 3 or result.shape[-1] not in (3, 7):
        raise ValueError("Expected one visual target direction per vector sequence")
    yaw = np.arctan2(grip[:, 1], grip[:, 0])
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None] * (-1. if inverse else 1.)
    indices = (0, 3) if result.shape[-1] == 7 else (0,)
    for i in indices:
        x, y = result[..., i].copy(), result[..., i + 1].copy()
        result[..., i], result[..., i + 1] = c*x+s*y, -s*x+c*y
    return result


class GoalFrameSmolVLA(PriorSmolVLA):
    def __init__(self, device, layout, mode):
        super().__init__(device, layout, mode)
        self.detector = deepcopy(self.prior).eval().requires_grad_(False)
        self.policy.config.input_features[OBS_STATE] = PolicyFeature(FeatureType.STATE, (16,))

    def initialize_visual(self, path):
        values = load_file(path, device=str(self.actor.device))
        self._copy_weights(values, PriorSmolVLA.weights(self))
        self.detector.load_state_dict(self.prior.state_dict())
        with torch.no_grad():
            self.policy.model.state_proj.weight[:, 13:16].zero_()

    @torch.no_grad()
    def estimate(self, images, pose):
        views = torch.as_tensor(np.array(images, copy=True), device=self.actor.device, dtype=torch.float32) / 255.
        state = torch.from_numpy(encoded(pose, self.layout, self.mode)).to(self.actor.device)
        _, xyz = self.detector(views, state)
        return xyz.cpu().numpy()

    def batch(self, images, pose, instructions):
        if np.asarray(images).dtype != np.uint8 or len(images) != len(instructions):
            raise ValueError("Expected actual camera RGB and instruction text")
        visual = self.estimate(images, pose)
        relative = express((visual - pose[:, :3])[:, None], visual)[:, 0]
        measured = encoded(pose, self.layout, self.mode)
        features = np.concatenate((measured, relative.astype(np.float32)), axis=1)
        return self.actor.batch(images, features, instructions)

    def training_loss(self, images, pose, prompts, labels, goal, approach, *, flow):
        visual = self.estimate(images, pose)
        local = express(labels, visual)
        return super().training_loss(images, pose, prompts, local, goal, approach, flow=flow)

    def predict(self, images, pose, instructions, *, generator=None):
        local = super().predict(images, pose, instructions, generator=generator)
        return express(local, self.estimate(images, pose), inverse=True)

    def weights(self):
        return super().weights() | {f"frozen_detector.{k}": v for k, v in self.detector.state_dict().items()}

    @staticmethod
    def _copy_weights(values, targets):
        if values.keys() != targets.keys():
            raise ValueError("Incomplete target-frame checkpoint")
        with torch.no_grad():
            for key, tensor in targets.items():
                tensor.copy_(values[key])

    def _frame_metadata(self):
        return super()._metadata() | dict(prior=GOAL_FRAME, flow_noise_scale=str(NOISE_SCALE), internal_state_dim="16")

    def checkpoint(self, path):
        save_file({k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k,v in self.weights().items()},
                  path, metadata=self._frame_metadata())

    def restore(self, path):
        with safe_open(path, framework="pt") as source:
            if source.metadata() != self._frame_metadata():
                raise ValueError("Incorrect target-frame model")
        self._copy_weights(load_file(path, device=str(self.actor.device)), self.weights())
        self.prior.eval()
