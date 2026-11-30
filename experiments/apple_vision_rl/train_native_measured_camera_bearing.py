"""Train the VLA prefix directly on witnessed wrist-camera handoff geometry."""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch.nn import functional as F

from . import train_native_visual_motion_pairs as curriculum
from .build_verified_wrist_panorama_grounding import wrist_pixel
from .continuous_chunk import EXECUTE_STEPS, MAX_JOINT_AGE_NS, PERIOD_NS
from .continuous_dataset import age_allowed
from .continuous_joint_observation import TCP_AND_JOINTS, index_frames
from .fit_continuous_launch_balance import PROMPT
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read
from .parked_scene import CAMERA, TCP, WRIST_FOV, wrist_orientation_in_shell


SCHEMA = "native-action-actual-camera-bearing-progress-v1"
OPTICAL_TO_SHELL = wrist_orientation_in_shell().as_matrix()


def bearing(p,q,target):
    center = p+q@(p.new_tensor(CAMERA-TCP))
    local = (q@p.new_tensor(OPTICAL_TO_SHELL)).transpose(-1,-2)@(target-center).unsqueeze(-1)
    return F.normalize(local.squeeze(-1),dim=-1,eps=1.e-6)


def steering_loss(start,goal,forecast):
    desired,actual = goal-start,forecast-start
    full = desired.square().sum(dim=-1)
    aligned = (desired*actual).sum(dim=-1)/full.clamp_min(.025**2)
    gates = full>=.025**2
    gain = (F.relu(.70-aligned).square()*gates).sum()/gates.sum().clamp_min(1)
    position = F.smooth_l1_loss(forecast/.10,goal/.10,beta=.50)
    # Aim for the existing padded image's active rectangle, not the image center or an invented grasp.
    tangent = float(np.tan(WRIST_FOV/2.))
    bounds = forecast.new_tensor([.94*tangent,.68*tangent])
    margin = (F.relu(forecast[...,1:].abs()-forecast[...,:1]*bounds)/.20).square().mean()
    return .55*position+.31*gain+.14*margin, (position,gain,margin)


def measured_handoffs(a):
    x,s,commands,groups,pins = curriculum.observed_camera_bank(a)
    rows = read(a.camera_handoffs)["rows"]
    frames = {}
    target, after = [], []
    for i,r in enumerate(rows):
        tape = Path(r["recording"])/"samples.jsonl"
        if str(tape) not in pins or r["after_ns"]-r["stamp_ns"]!=EXECUTE_STEPS*PERIOD_NS:
            raise ValueError("Use the already measured endpoint after this exact executable horizon")
        if tape not in frames:
            frames[tape] = index_frames(tape)
        start, finish = (frames[tape][r[k]] for k in ("stamp_ns","after_ns"))
        measured = np.asarray(finish["measured"])
        point = np.asarray(r["point_for_training_score_only"])
        if (measured.shape!=(8,) or point.shape!=(3,) or not np.isfinite(np.r_[measured,point]).all() or
                not age_allowed(finish,"feedback_ns",MAX_JOINT_AGE_NS) or wrist_pixel(measured,point) is None or
                not np.allclose(np.r_[start["measured"],start["measured_joints"][:6]],s[i],rtol=0.,atol=1.e-7)):
            raise ValueError("The post-action bearing must come from the same independently witnessed motor/camera timeline")
        target.append(point)
        after.append(measured)
    target,after = np.asarray(target),np.asarray(after)
    src = torch.from_numpy(s[:,:3])
    start_rot = src.new_tensor(Rotation.from_quat(s[:,3:7]).as_matrix())
    finish_rot = src.new_tensor(Rotation.from_quat(after[:,3:7]).as_matrix())
    point = src.new_tensor(target)
    initial = bearing(src,start_rot,point).numpy()
    final = bearing(src.new_tensor(after[:,:3]),finish_rot,point).numpy()
    return x,s,commands,target,initial,final,groups,pins|fingerprints([Path(__file__)])


def run(a):
    image,states,commands,targets,initial,final,groups,pins = measured_handoffs(a)
    stock = curriculum.whole.baseline.pinch.full
    previous,save = stock.wrist_flow,stock.save
    rng = np.random.default_rng(72673)
    generator = torch.Generator().manual_seed(72623)
    keys = sorted(groups["measured_acquisition"])
    if set(keys)!=set(groups["measured_hold_and_approach"]):
        raise ValueError("Both camera contexts must be witnessed in the same tree cohort")
    count = Counter()
    step = 0

    def learn(model,arm,images,measured,words,actions):
        nonlocal step
        old,ctx = previous(model,arm,images,measured,words,actions)
        step += 1
        if step%12!=1:
            return old,ctx
        tree = keys[(step//12)%len(keys)]
        i = [int(rng.choice(groups[k][tree])) for k in curriculum.CAMERA_KINDS]
        forecast = curriculum.whole.baseline.reserve.sampled_actions(model,image[i],states[i],[PROMPT]*len(i),generator)
        q = forecast.new_tensor(states[i,8:],dtype=torch.float32)
        p,r = arm(arm.joints(q,forecast[:,:EXECUTE_STEPS]))
        new = bearing(p[:,-1],r[:,-1],p.new_tensor(targets[i]))
        lens,stats = steering_loss(new.new_tensor(initial[i]),new.new_tensor(final[i]),new)
        secure = curriculum.keep_open_loss(forecast)
        raw,_ = curriculum.whole.handoff_loss(arm,states[i],forecast,commands[i])
        count[tree] += 1
        print(json.dumps(dict(step=step,camera_bearing_tree=tree,lens=float(lens.detach()),
                 hold_open=float(secure.detach()), measured_camera_terms=[float(s.detach()) for s in stats])),flush=True)
        return old+.44*lens+.24*secure+.25*raw,ctx

    def signed(path,doc):
        if path.name=="protocol.json":
            if any(doc["inputs"][k]!=pins[k] for k in doc["inputs"].keys() & pins.keys()):
                raise ValueError("Different source files cannot confirm the same camera sequence")
            doc |= dict(inputs=doc["inputs"]|pins,actual_camera_bearing=SCHEMA,actual_bearing_windows=len(image),
                        geometry_is_training_loss_only=True)
        if path.name=="fit.json":
            require_hashes(pins)
            if set(count)!=set(keys) or min(count.values())<3:
                raise ValueError("Camera steering was not trained at multiple witnessed motion starts on every tree")
            doc["results"][TCP_AND_JOINTS] |= dict(actual_camera_bearing=SCHEMA,bearing_updates=dict(count))
        return save(path,doc)

    with patch.object(stock,"wrist_flow",learn),patch.object(stock,"save",signed):
        curriculum.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","labels","fit","branch","shift-evidence","urdf","wrist","axis","joint4","local-pinch",
              "continuation","handoffs","direct","shifted-data","shifted-labels","pairs","camera-handoffs","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--visited",type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--steps",type=int,default=360)
    p.add_argument("--lr",type=float,default=5.e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    if a.steps<180 or a.lr<=0.:
        p.error("Train the full harvest and observed camera progress, not a short synthetic fit")
    torch.set_num_threads(2)
    run(a)
