"""Use measured local Lite6 reach as training supervision; leave execution unchanged."""

import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from . import fit_continuous_contact_balance as contact, train_wide_orchard_bridge as wide
from .continuous_chunk import MAX_STEP_M, MAX_STEP_RAD
from .continuous_time_scaling import MAX_PREFIX_NS, RATE_FRACTION
from .paper.approach_capture import fingerprints
from .paper.joint_stations import read
from .parked_scene import JOINTS, MountedArm, TCP

ANGULAR_WEIGHT_M = .15
EXCESS_TOLERANCE_M = .0015


def twist_jacobian(plant,q):
    p,orientation = np.zeros(3),Rotation.identity()
    positions, axes = [],[]
    joints = iter(q)
    for xyz,attitude,axis in plant.parts:
        p = p+orientation.apply(xyz)
        orientation *= attitude
        if axis is not None:
            positions.append(p.copy())
            axes.append(orientation.apply(axis))
            orientation *= Rotation.from_rotvec(axis*next(joints))
    tip = p+orientation.apply(TCP)
    axes = np.asarray(axes)
    return np.concatenate((np.cross(axes,tip-np.asarray(positions)),ANGULAR_WEIGHT_M*axes),axis=1).T


def max_progress(urdf):
    entries = {e.get("name"):e for e in urdf.findall("joint")}
    rate = np.asarray([float(entries[j].find("limit").get("velocity")) for j in JOINTS])
    if not np.isfinite(rate).all() or np.any(rate<=0.):
        raise ValueError("Invalid native Lite6 servo rates")
    return RATE_FRACTION * rate * MAX_PREFIX_NS / 1.5e9


def bounded_residual(matrix,low,high,target):
    jt = matrix.mT
    gram = jt@matrix
    rhs = jt@target.unsqueeze(-1)
    reg = torch.eye(6,device=matrix.device,dtype=matrix.dtype)*.002**2
    speed = torch.linalg.matrix_norm(gram,ord="fro").clamp_min(.0001).unsqueeze(-1).unsqueeze(-1)
    step = torch.linalg.solve(gram+reg,rhs).clamp(low.unsqueeze(-1),high.unsqueeze(-1))
    for _ in range(14):
        step = (step+(rhs-gram@step)/speed).clamp(low.unsqueeze(-1),high.unsqueeze(-1))
    return torch.linalg.vector_norm((matrix@step).squeeze(-1)-target,dim=-1)


def measures(plant,progress,measured,predicted,teacher):
    q = np.asarray(measured)[:,8:14]
    if q.shape!=(len(predicted),6) or np.any(q<plant.lower-1.e-5) or np.any(q>plant.upper+1.e-5):
        raise ValueError("Expected genuine measured Lite6 joints within the URDF")
    q = np.clip(q,plant.lower,plant.upper)
    items = [np.stack([twist_jacobian(plant,a) for a in q]),
             np.maximum(-progress,plant.lower-q),np.minimum(progress,plant.upper-q),
             np.array([MAX_STEP_M]*3+[MAX_STEP_RAD*ANGULAR_WEIGHT_M]*3)]
    matrix,low,high,scale = (torch.as_tensor(x,dtype=torch.float32,device=teacher.device) for x in items)
    anchor = bounded_residual(matrix,low,high,teacher[:,0,:6].float()*scale)
    candidate = bounded_residual(matrix,low,high,predicted[:,0,:6].float()*scale)
    return anchor,candidate


def train(a):
    urdf = ET.parse(a.urdf).getroot()
    plant = MountedArm(urdf)
    progress = max_progress(urdf)
    constrained, write = contact.constrained_flow,wide.save
    if not 0. < a.reach_weight <= 2.:
        raise ValueError("Expected a positive, bounded local reach loss weight")
    if not math.isfinite(a.lr) or a.lr<=0. or a.steps<1:
        raise ValueError("Invalid VLA adaptation schedule")

    def reached(actor, images, feedback, prompt, targets):
        joint_loss = contact.losses_on_clean

        def losses(velocity,teacher,noise,time):
            move,jaw,limit = joint_loss(velocity,teacher,noise,time)
            clean = teacher + time[:,None,None]*(noise-teacher-velocity)
            reference,prediction = measures(plant,progress,feedback,clean,teacher)
            excess = F.relu(prediction-reference.detach()-EXCESS_TOLERANCE_M)/MAX_STEP_M
            return move+a.reach_weight*F.huber_loss(excess,torch.zeros_like(excess),delta=.16),jaw,limit

        with patch.object(contact,"losses_on_clean",losses):
            return constrained(actor,images,feedback,prompt,targets)

    def signed(path,document):
        if path.name=="protocol.json":
            document |= dict(research_local_reach_weight=a.reach_weight,
                measured_joint_linearization="first native 100ms action from feedback; excess over demo residual",
                inputs=document["inputs"]|fingerprints([a.urdf,Path(__file__)]))
        return write(path,document)

    with patch.object(contact,"constrained_flow",reached),patch.object(wide,"save",signed):
        wide.fit(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","fit","output","urdf"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--steps",type=int,default=900)
    p.add_argument("--lr",type=float,default=1.4e-5)
    p.add_argument("--reach-weight",type=float,default=1.)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    train(p.parse_args())
