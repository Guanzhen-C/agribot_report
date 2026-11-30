"""Condition the native VLA on its own wrist image features, not a target pose."""

from contextlib import contextmanager

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from torch import nn

from .continuous_joint_actor import JointStateSmolVLA
from .continuous_joint_observation import TCP_AND_JOINTS
from .continuous_rgb_grounding import RGBGrounding


SCHEMA = "lite6-smolvla-measured-wrist-contact-feature-v1"
HEATMAP_SCHEMA = "orchard-physical-tcp-contact-projection-v1"
WEIGHT = .15


def image_delta(out, encoded):
    if out.ndim not in (2,3) or out.shape[0] != encoded.shape[0] or out.shape[-1] != encoded.shape[-1]:
        raise ValueError("The VLA state token shape no longer matches the optical adapter")
    if out.ndim == 3:
        encoded = encoded[:,None,:]
    return out + WEIGHT*encoded.to(out).tanh()


class WristContactSmolVLA(JointStateSmolVLA):
    def __init__(self, device, layout, mode):
        if mode != TCP_AND_JOINTS:
            raise ValueError("This experiment requires both cameras and measured joint feedback")
        super().__init__(device,layout,mode)
        self.optics = RGBGrounding().to(device).eval().requires_grad_(False)
        width = self.policy.model.state_proj.out_features
        self.adapter = nn.Sequential(nn.Linear(5,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,width)).to(device)
        self.reset_adapter()

    def reset_adapter(self):
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def load_reference(self, native, optical):
        JointStateSmolVLA.restore(self,native)
        with safe_open(optical,framework="pt") as f:
            if f.metadata() != {"schema": HEATMAP_SCHEMA}:
                raise ValueError("Only the tested RGB contact encoder is accepted")
        self.optics.load_state_dict(load_file(optical,device=str(self.actor.device)),strict=True)
        self.reset_adapter()

    @contextmanager
    def condition(self, images, *, active=True):
        if not active:
            yield
            return
        if images.ndim != 5 or images.shape[1:] != (2,3,256,256):
            raise ValueError("Expected the live wrist and overview images")
        with torch.no_grad():
            wrist = torch.from_numpy(np.ascontiguousarray(images[:,0])).to(self.actor.device).float()/127.5-1.
            camera = torch.zeros(len(wrist),dtype=torch.long,device=wrist.device)
            signal = self.optics.readout(self.optics.map(wrist,camera))
        delta = self.adapter(signal)
        hook = self.policy.model.state_proj.register_forward_hook(lambda _module,_args,out: image_delta(out,delta))
        try:
            yield
        finally:
            hook.remove()

    @torch.no_grad()
    def predict(self, images, pose, instructions, *, generator=None, active=True):
        with self.condition(images,active=active):
            return super().predict(images,pose,instructions,generator=generator)

    def trainable(self):
        return [*self.actor.weights.values(),*self.adapter.parameters()]

    def wrist_weights(self):
        return self.actor.weights | {f"contact_feature.{k}":v for k,v in self.optics.state_dict().items()} | {
            f"contact_adapter.{k}":v for k,v in self.adapter.named_parameters()}

    def checkpoint(self, output):
        values = {k:v.detach().to("cpu",torch.bfloat16).contiguous() for k,v in self.wrist_weights().items()}
        save_file(values,output,metadata=self._metadata() | {"contact_features":SCHEMA})

    def restore(self, path):
        with safe_open(path,framework="pt") as f:
            if f.metadata() != self._metadata() | {"contact_features":SCHEMA}:
                raise ValueError("The selected checkpoint is not a matching wrist-augmented VLA")
        present, weights = load_file(path,device=str(self.actor.device)),self.wrist_weights()
        if present.keys() != weights.keys():
            raise ValueError("Missing optical adapter or native action weights")
        with torch.no_grad():
            for name,param in weights.items():
                param.copy_(present[name])
