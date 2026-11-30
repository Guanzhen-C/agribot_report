"""Inject learned panorama evidence into the native VLA, without a target field."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file,save_file
import torch
from torch import nn

from .build_panorama_visible_contacts import SCHEMA as OPTICAL_SCHEMA
from .fit_panorama_visible_contacts import PanoramaRGB
from .native_joint_actor import NativeJointSmolVLA


SCHEMA = "lite6-native-panorama-grounded-state-token-v1"


class GroundedNativeJointVLA(NativeJointSmolVLA):
    def __init__(self,device,layout,urdf):
        super().__init__(device,layout,urdf)
        self.image_only = PanoramaRGB().to(device).eval().requires_grad_(False)
        width = self.policy.model.state_proj.out_features
        self.adapter = nn.Sequential(nn.Linear(5,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,width)).to(device)
        nn.init.zeros_(self.adapter[-1].weight)
        nn.init.zeros_(self.adapter[-1].bias)

    def _metadata(self):
        return super()._metadata()|dict(image_only_context=SCHEMA)

    def initialize(self,model,optical):
        with patch.object(self,"_metadata",lambda:NativeJointSmolVLA._metadata(self)):
            NativeJointSmolVLA.restore(self,model)
        with safe_open(optical,framework="pt") as source:
            if source.metadata()!={"schema":OPTICAL_SCHEMA}:
                raise ValueError("Require the tested image-only optical checkpoint")
        self.image_only.load_state_dict(load_file(optical,device=str(self.actor.device)))

    def bundle(self):
        return self.actor.weights | {f"panorama.{k}":v for k,v in self.image_only.state_dict().items()} | {
            f"panorama_adapter.{k}":v for k,v in self.adapter.named_parameters()}

    def checkpoint(self,output):
        save_file({k:v.detach().to("cpu",torch.bfloat16).contiguous() for k,v in self.bundle().items()},
                  output,metadata=self._metadata())

    def restore(self,path):
        with safe_open(path,framework="pt") as source:
            if source.metadata()!=self._metadata():
                raise ValueError("Only the tested grounded native action contract may be loaded")
        restored,pinned = load_file(path,device=str(self.actor.device)),self.bundle()
        if restored.keys()!=pinned.keys():
            raise ValueError("The VLA and learned visual adapter must be deployed together")
        with torch.no_grad():
            for k,v in pinned.items():
                v.copy_(restored[k])

    def trainable(self):
        return [*self.actor.weights.values(),*self.adapter.parameters()]

    @contextmanager
    def condition(self,frames,enabled=True):
        if not enabled:
            yield
            return
        if frames.ndim!=5 or frames.shape[1:]!=(2,3,256,256):
            raise ValueError("Require the original two measured camera inputs")
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(frames[:,1])).to(self.actor.device).float()/127.5-1.
            camera = torch.ones(len(x),dtype=torch.int64,device=x.device)
            feature = self.image_only.readout(self.image_only.map(x,camera))
        offset = .35*self.adapter(feature).tanh()

        def inject(_m,_a,out):
            if out.shape[0]!=len(x) or out.shape[-1]!=offset.shape[-1] or out.ndim not in (2,3):
                raise RuntimeError("Native state-token dimensions changed")
            return out + (offset[:,None] if out.ndim==3 else offset).to(out)

        hook = self.policy.model.state_proj.register_forward_hook(inject)
        try:
            yield
        finally:
            hook.remove()

    def flow_loss(self,images,measured,instruction,targets):
        with self.condition(images):
            return super().flow_loss(images,measured,instruction,targets)

    def predict_native(self,images,measured,instruction,*,generator,enabled=True):
        with self.condition(images,enabled=enabled):
            return super().predict_native(images,measured,instruction,generator=generator)
