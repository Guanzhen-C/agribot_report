"""SmolVLA whose output parameterization is a bounded mounted Lite6 trajectory."""

from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from .continuous_chunk import ACTION_DIM, EXECUTE_STEPS, HORIZON
from .continuous_joint_actor import JointStateSmolVLA
from .continuous_joint_observation import TCP_AND_JOINTS
from .continuous_smolvla import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
from .native_joint_chunk import NativeChunk, SCHEMA
from .continuous_dataset import sha256


class NativeJointSmolVLA(JointStateSmolVLA):
    def __init__(self,device,layout,urdf):
        super().__init__(device,layout,TCP_AND_JOINTS)
        self.native = NativeChunk(urdf)
        self.mounted_urdf_sha256 = sha256(urdf)

    def _metadata(self):
        return super()._metadata()|dict(native_latent=SCHEMA,mounted_urdf_sha256=self.mounted_urdf_sha256)

    def load_cartesian_prior(self,weights):
        with patch.object(self,"_metadata",lambda:JointStateSmolVLA._metadata(self)):
            self.restore(weights)

    def flow_loss(self,images,measured,instruction,targets):
        if targets.shape!=(len(images),HORIZON,ACTION_DIM) or not np.isfinite(targets).all() or np.any(np.abs(targets)>1.):
            raise ValueError("Six normalized real joint increments and the physical jaw are required")
        data = self.batch(images,measured,instruction)
        data[ACTION] = torch.from_numpy(targets).to(self.actor.device)
        policy = self.policy
        core = policy.model
        desired = policy.prepare_action(data)
        noise = core.sample_noise(desired.shape,desired.device)
        t = core.sample_time(len(images),desired.device)
        predicted = []
        handle = core.action_out_proj.register_forward_hook(lambda _m,_i,v:predicted.append(v))
        try:
            with self.actor.autocast():
                rgb,masks = policy.prepare_images(data)
                native = core(rgb,masks,data[OBS_LANGUAGE_TOKENS],data[OBS_LANGUAGE_ATTENTION_MASK],
                              policy.prepare_state(data),desired,noise=noise,time=t)
        finally:
            handle.remove()
        if len(predicted)!=1 or predicted[0].shape!=desired.shape:
            raise RuntimeError("The installed native SmolVLA no longer exposes the expected action field")
        actual = desired[...,:ACTION_DIM]
        field = predicted[0][...,:ACTION_DIM].float()
        error = t[:,None,None]*(noise[...,:ACTION_DIM]-actual-field)
        joints = error[:,:EXECUTE_STEPS,:6].cumsum(dim=1)
        jaw = error[:,:EXECUTE_STEPS,6]
        return (native[...,:ACTION_DIM].float().mean()
                + .55*F.huber_loss(joints,torch.zeros_like(joints),delta=.2)
                + .35*F.huber_loss(jaw,torch.zeros_like(jaw),delta=.2))

    def predict_native(self,images,measured,instruction,*,generator):
        data = self.batch(images,measured,instruction)
        shape = (len(images),HORIZON,self.policy.config.max_action_dim)
        noise = torch.randn(shape,generator=generator).to(self.actor.device)
        with self.actor.autocast():
            raw = self.policy.predict_action_chunk(data,noise=noise).float().cpu().numpy()
        return [self.native.decode(p,z) for p,z in zip(measured,raw,strict=True)]
