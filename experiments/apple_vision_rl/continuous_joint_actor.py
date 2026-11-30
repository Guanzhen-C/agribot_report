"""Keep the SmolVLA action expert and add six measured channels to its state token."""

import json

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch

from .continuous_chunk import HORIZON, SCHEMA
from .continuous_joint_observation import INPUT_SCHEMA, JOINT_INPUT_DIM, TCP_DIM, contract, encoded
from .continuous_smolvla import BASE_REVISION, VIEW_SHAPE, ContinuousSmolVLA
from vla_policy import OBS_STATE, FeatureType, PolicyFeature


class JointStateSmolVLA(ContinuousSmolVLA):
    def __init__(self, device, layout, mode):
        super().__init__(device, HORIZON)
        self.layout, self.mode = layout, mode
        self.input_contract = contract(layout, mode)
        projection = self.policy.model.state_proj
        if projection.in_features < JOINT_INPUT_DIM or not projection.weight.requires_grad:
            raise RuntimeError("The stock SmolVLA state projection cannot learn the measured joint channels")
        self.policy.config.input_features[OBS_STATE] = PolicyFeature(FeatureType.STATE,(self.input_contract["state_dim"],))

    def initialize(self, legacy_checkpoint):
        super().restore(legacy_checkpoint)
        # The padded columns are unused in the original actor. Both variants start identically.
        with torch.no_grad():
            self.policy.model.state_proj.weight[:, TCP_DIM:JOINT_INPUT_DIM].zero_()

    def batch(self, images, packet, instructions):
        views = np.asarray(images)
        if (views.dtype != np.uint8 or views.shape != (len(instructions), *VIEW_SHAPE) or
                any(not isinstance(t,str) or not t.strip() for t in instructions)):
            raise ValueError("Expected both real RGB views and a language instruction for each state")
        features = encoded(packet, self.layout, self.mode)
        if features.shape != (len(instructions), self.input_contract["state_dim"]):
            raise ValueError("The visual batch and measured arm feedback do not match")
        return self.actor.batch(views, features, instructions)

    def _metadata(self):
        return dict(schema=INPUT_SCHEMA, action_schema=SCHEMA,input_contract=json.dumps(self.input_contract,sort_keys=True),
                    base_revision=BASE_REVISION, horizon=str(self.horizon), view_order="wrist,overview")

    def checkpoint(self, output):
        weights = {name: value.detach().to(device="cpu",dtype=torch.bfloat16).contiguous()
                   for name,value in self.actor.weights.items()}
        save_file(weights, output, metadata=self._metadata())

    def restore(self, path):
        with safe_open(path, framework="pt") as file:
            if file.metadata() != self._metadata():
                raise ValueError("This checkpoint does not match the registered robot-state contract")
        values = load_file(path, device=str(self.actor.device))
        if values.keys() != self.actor.weights.keys():
            raise ValueError("The action expert checkpoint is incomplete")
        with torch.no_grad():
            for name,target in self.actor.weights.items():
                target.copy_(values[name])
