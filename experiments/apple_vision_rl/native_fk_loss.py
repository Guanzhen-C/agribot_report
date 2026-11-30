"""Use the installed Lite6 kinematics to preserve demonstrated motion in training."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .native_joint_chunk import NativeChunk
from .parked_scene import TCP


def skew(axis):
    x,y,z = axis
    return [[0.,-z,y],[z,0.,-x],[-y,x,0.]]


class TrajectoryFK(nn.Module):
    def __init__(self,urdf):
        super().__init__()
        plant = NativeChunk(urdf)
        parts = plant.arm.parts
        self.axes = tuple(i for i,p in enumerate(parts) if p[2] is not None)
        self.register_buffer("origins",torch.as_tensor(np.asarray([r[0] for r in parts]),dtype=torch.float32))
        self.register_buffer("rotations",torch.as_tensor(np.asarray([r[1].as_matrix() for r in parts]),dtype=torch.float32))
        axes = [skew(r[2]) if r[2] is not None else np.zeros((3,3)) for r in parts]
        self.register_buffer("hat",torch.as_tensor(np.asarray(axes),dtype=torch.float32))
        self.register_buffer("tcp",torch.as_tensor(TCP,dtype=torch.float32))
        self.register_buffer("low",torch.as_tensor(plant.arm.lower,dtype=torch.float32))
        self.register_buffer("high",torch.as_tensor(plant.arm.upper,dtype=torch.float32))
        self.register_buffer("rate",torch.as_tensor(plant.rate_step,dtype=torch.float32))
        self.register_buffer("eye",torch.eye(3,dtype=torch.float32))

    def joints(self,measured,actions):
        q = measured.float().clamp(self.low,self.high)
        path = []
        for z in actions[...,:6].float().clamp(-1.,1.).unbind(dim=1):
            negative = torch.minimum(self.rate,q-self.low)
            positive = torch.minimum(self.rate,self.high-q)
            q = q+z*torch.where(z>=0.,positive,negative)
            path.append(q)
        return torch.stack(path,dim=1)

    def forward(self,angles):
        if angles.shape[-1]!=6:
            raise ValueError("Native mounted Lite6 has exactly six joints")
        shape = angles.shape[:-1]
        x = angles.float()
        location = torch.zeros((*shape,3),dtype=x.dtype,device=x.device)
        R = self.eye.expand(*shape,3,3)
        joint = 0
        for i, (offset,fixed) in enumerate(zip(self.origins,self.rotations,strict=True)):
            location = location+(R@offset)
            R = R@fixed
            if i in self.axes:
                a = x[...,joint,None,None]
                K = self.hat[i]
                R = R@(self.eye+torch.sin(a)*K+(1.-torch.cos(a))*(K@K))
                joint += 1
        return location+(R@self.tcp), R


def demonstrated_progress(current,expected,generated):
    desired = expected-current
    output = generated-current
    square = desired.square().sum(-1)
    taken = (output*desired).sum(-1)/square.clamp_min(.006**2)
    valid = square>=.006**2
    return (F.relu(.65-taken).square()*valid).sum()/valid.sum().clamp_min(1)


def trajectory_loss(model,measured,clean,teacher):
    q = torch.as_tensor(measured,dtype=torch.float32,device=clean.device)
    expected,expected_rot = model(model.joints(q,teacher[:,:4]))
    predicted,predicted_rot = model(model.joints(q,clean[:,:4]))
    anchor,_ = model(q)
    bias = clean.new_tensor([.15,.225,.275,.35])
    position = (F.smooth_l1_loss(predicted/.04,expected/.04,reduction="none",beta=.25).mean(dim=(0,2))*bias).sum()
    attitude = F.smooth_l1_loss(predicted_rot/.2,expected_rot/.2,beta=.25)
    progress = demonstrated_progress(anchor,expected[:,-1],predicted[:,-1])
    return position+.18*attitude+.25*progress, progress
