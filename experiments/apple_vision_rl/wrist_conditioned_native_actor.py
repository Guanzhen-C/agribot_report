"""Condition the existing native VLA flow field on features of its real wrist frame."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
import torch
from torch import nn

from .build_wrist_aperture_views import SCHEMA as APERTURE_SCHEMA,SIZE
from .fit_wrist_aperture_readiness import WristOptics
from .grounded_native_joint_actor import GroundedNativeJointVLA


SCHEMA="native-vla-full-wrist-readiness-context-v1"


def as_optical(images):
    if images.ndim!=5 or images.shape[1:]!=(2,3,256,256) or images.dtype!=np.uint8:
        raise ValueError("Only the original measured wrist RGB and panorama may be conditioned")
    assert SIZE==160
    batch = np.zeros((len(images),3,SIZE,SIZE),dtype=np.uint8)
    for k in range(len(batch)):
        resized = Image.fromarray(np.ascontiguousarray(images[k,0,:,32:224,:].transpose(1,2,0)))
        resized = resized.resize((SIZE,3*SIZE//4),Image.Resampling.LANCZOS)
        batch[k,:,SIZE//8:7*SIZE//8] = np.asarray(resized).transpose(2,0,1)
    return batch


def learned_jaw(velocity,context,projection):
    if velocity.ndim!=3 or len(velocity)!=len(context) or velocity.shape[-1]<7:
        raise ValueError("Only the VLA's native multi-actuator velocity field can be conditioned")
    local = context[:,None,:].expand(-1,velocity.shape[1],-1)
    change = .45*projection(torch.cat((local,velocity[...,6:7].float()),dim=-1)).tanh()
    return torch.cat((velocity[...,:6],velocity[...,6:7]+change.to(velocity),velocity[...,7:]),dim=-1)


class WristConditionedNativeVLA(GroundedNativeJointVLA):
    def __init__(self,device,layout,urdf):
        super().__init__(device,layout,urdf)
        width=self.policy.model.state_proj.out_features
        self.wrist_optics=WristOptics().to(device).eval().requires_grad_(False)
        self.wrist_adapter=nn.Sequential(nn.LayerNorm(41),nn.Linear(41,width)).to(device)
        self.jaw_adapter=nn.Sequential(nn.Linear(42,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,1)).to(device)
        for branch in (self.wrist_adapter,self.jaw_adapter):
            nn.init.zeros_(branch[-1].weight)
            nn.init.zeros_(branch[-1].bias)

    def _metadata(self):
        return super()._metadata()|dict(wrist_readiness_context=SCHEMA)

    def bundle(self):
        out=super().bundle()
        for key,net in (("wrist_optics",self.wrist_optics),("wrist_adapter",self.wrist_adapter),("jaw_adapter",self.jaw_adapter)):
            out |= {f"{key}.{name}":v for name,v in net.state_dict().items()}
        return out

    def bootstrap(self,vla,optics):
        with (patch.object(self,"_metadata",lambda:GroundedNativeJointVLA._metadata(self)),
              patch.object(self,"bundle",lambda:GroundedNativeJointVLA.bundle(self))):
            super().restore(vla)
        with safe_open(optics,framework="pt") as f:
            if f.metadata()!={"schema":APERTURE_SCHEMA,"variant":"full"}:
                raise ValueError("A crop-only or unsupervised prior cannot be admitted as the stock wrist encoder")
        self.wrist_optics.load_state_dict(load_file(optics,device=str(self.actor.device)))

    def trainable(self):
        return super().trainable()+[*self.wrist_adapter.parameters(),*self.jaw_adapter.parameters()]

    @contextmanager
    def condition(self,frames,enabled=True):
        if not enabled:
            yield
            return
        with torch.no_grad():
            sampled=torch.from_numpy(as_optical(frames)).to(self.actor.device).float()/127.5-1.
            hidden=self.wrist_optics.feature(self.wrist_optics.image(sampled))
            observation=torch.cat((hidden,self.wrist_optics.readiness(hidden).tanh()),dim=-1)
        offset=.25*self.wrist_adapter(observation).tanh()

        def state_token(_m,_i,state):
            return state+(offset[:,None] if state.ndim==3 else offset).to(state)

        def native_field(_m,_i,velocity):
            return learned_jaw(velocity,observation,self.jaw_adapter)

        with super().condition(frames):
            a=self.policy.model.state_proj.register_forward_hook(state_token)
            b=self.policy.model.action_out_proj.register_forward_hook(native_field,prepend=True)
            try:
                yield
            finally:
                b.remove()
                a.remove()
