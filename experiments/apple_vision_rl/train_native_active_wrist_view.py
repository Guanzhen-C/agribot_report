"""Train native VLA prefixes to regain and retain the wrist view on physical tapes."""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import train_native_measured_camera_bearing as optics, train_native_post_turn_approach as advance
from .continuous_chunk import EXECUTE_STEPS
from .continuous_joint_observation import TCP_AND_JOINTS
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read
from .parked_scene import WRIST_FOV


SCHEMA = "native-vla-real-active-wrist-view-v1"
VISUAL_ROLES = ("measured_acquisition", "measured_hold_and_approach")


def frustum_cost(bearing):
    slope = bearing.new_tensor([120.,88.])*float(np.tan(WRIST_FOV/2.))/128.
    # The first axis is forward; restrict the remaining axes to the measured image window.
    forward = bearing[...,:1]
    outside = F.relu(bearing[...,1:].abs()-forward*slope)
    return (outside/.30).square().mean()+(F.relu(.025-forward)/.30).square().mean()


def run(a):
    views,state,teacher,points,initial,goal,groups,pins = optics.measured_handoffs(a)
    d = read(a.camera_handoffs)
    trees = sorted(groups[VISUAL_ROLES[0]])
    if (len(trees)<6 or set(trees)!=set(groups[VISUAL_ROLES[1]]) or
            d.get("actual_additions",0)<12 or sum(d.get("added_acquisition",{}).values())<4):
        raise ValueError("Require new real offscreen episodes together with measured approach on the same trees")
    extras = {tree:[i for i in groups[VISUAL_ROLES[0]][tree] if d["rows"][i].get("proof")] for tree in trees}
    pins |= fingerprints([Path(__file__)])
    stock = advance.recovery.sampled.pinch.full
    prior,save = stock.wrist_flow,stock.save
    rng = np.random.default_rng(79471)
    updates = Counter()
    extra_updates = Counter()
    step = 0

    def learn(model,arm,images,feedback,text,commands):
        nonlocal step
        loss,context = prior(model,arm,images,feedback,text,commands)
        step += 1
        if step%24!=17:
            return loss,context
        turn = step//24
        tree = trees[turn%len(trees)]
        # Keep the reference acquisition corpus on every tree; give real new interventions explicit updates.
        pool = extras[tree] if extras[tree] and (turn//len(trees))%2==0 else groups[VISUAL_ROLES[0]][tree]
        ids = [int(rng.choice(pool)),int(rng.choice(groups[VISUAL_ROLES[1]][tree]))]
        proposed = advance.recovery.sampled.same_noise_pair(model,views[ids],state[ids],int(rng.integers(2**31)))
        q = proposed.new_tensor(state[ids,8:],dtype=torch.float32)
        pose,rotation = arm(arm.joints(q,proposed[:,:EXECUTE_STEPS]))
        target = q.new_tensor(points[ids])[:,None,:]
        ray = optics.bearing(pose,rotation,target)
        point_loss,stats = optics.steering_loss(q.new_tensor(initial[ids]),q.new_tensor(goal[ids]),ray[:,-1])
        window = .50*frustum_cost(ray[:1,-1])+.50*frustum_cost(ray[1:])
        native,_ = optics.curriculum.whole.handoff_loss(arm,state[ids],proposed,teacher[ids])
        open_only = optics.curriculum.keep_open_loss(proposed)
        updates[tree] += 1
        extra_updates[tree] += int(ids[0] in extras[tree])
        print(json.dumps(dict(step=step,active_wrist_view_tree=tree,endpoint_window_loss=float(window.detach()),
                              acquisition_loss=float(point_loss.detach()),wrist_open_loss=float(open_only.detach()),
                              joint_position=float(stats[0].detach()))),flush=True)
        return loss+.63*point_loss+.36*window+.30*native+.26*open_only,context

    def signed(path,doc):
        if path.name=="protocol.json":
            if any(pins[k]!=doc["inputs"][k] for k in pins.keys()&doc["inputs"].keys()):
                raise ValueError("The new measured visual course disagrees with the whole task sources")
            doc |= dict(inputs=doc["inputs"]|pins,active_wrist_view=SCHEMA,active_view_trees=trees,
                        contact_point_training_only=True)
        if path.name=="fit.json":
            require_hashes(pins)
            if (set(updates)!=set(trees) or min(updates.values())<4 or
                    any(extra_updates[t]<2 for t in trees if extras[t])):
                raise ValueError("Reject a model without updates on the original and new measured visual course")
            doc["results"][TCP_AND_JOINTS] |= dict(active_wrist_view=SCHEMA,active_view_updates=updates,
                                                 new_acquisition_updates=extra_updates)
        return save(path,doc)

    with patch.object(stock,"wrist_flow",learn),patch.object(stock,"save",signed):
        advance.run(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","labels","fit","branch","shift-evidence","urdf","wrist","axis","joint4","local-pinch",
              "continuation","handoffs","direct","shifted-data","shifted-labels","pairs","camera-handoffs","fifth",
              "stem-progress","large-pinch","post-turn","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--visited",type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--steps",type=int,default=720)
    p.add_argument("--lr",type=float,default=3.5e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    if a.steps<720 or a.lr<=0.:
        p.error("Require repeated real optical updates without shortening the whole task course")
    torch.set_num_threads(2)
    run(a)
