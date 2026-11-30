"""Add witnessed fifth-axis reserve recovery to the complete native VLA curriculum."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import train_native_measured_camera_bearing as bearing
from .continuous_chunk import EXECUTE_STEPS, HORIZON
from .continuous_joint_observation import TCP_AND_JOINTS
from .export_physical_axis_recovery import SCHEMA as PHYSICAL
from .fit_continuous_launch_balance import PROMPT
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read
from .train_sampled_native_reserve import correction_loss, sampled_actions


SCHEMA = "native-vla-executed-fifth-axis-reserve-training-v1"
AXIS = 4


def open_examples(a):
    manifest = a.data/"manifest.json"
    bank = read(a.fifth)
    pins = fingerprints([manifest,a.urdf,a.fifth,Path(__file__)])
    archive = Path(bank["arrays"])
    if (bank["schema"]!=PHYSICAL or bank["joint"]!=AXIS+1 or str(archive) not in bank["inputs"] or
            any(bank["inputs"].get(str(p))!=pins[str(p)] for p in (manifest,a.urdf))):
        raise ValueError("Need the measured same-plant fifth-axis course")
    pins |= bank["inputs"]
    require_hashes(pins)
    rows = read(manifest)["rows"]
    held = {r["tree"] for r in rows if r["split"]!="train"}
    training = {(r["site"],r["tree"]) for r in rows if r["split"]=="train" and r["tree"] not in held}
    groups = defaultdict(list)
    for i,r in enumerate(bank["rows"]):
        if ((r["site"],r["tree"]) not in training or r["joint"]!=AXIS+1 or r["trace"] not in pins or
                not .020<=r["start_rad"]<.16 or r["fourth_target_margin_rad"]-r["start_rad"]<.0079):
            raise ValueError("Reject held scenes or missing real inward physical action")
        groups[r["tree"]].append(i)
    with np.load(archive,allow_pickle=False) as z:
        x,s,y = (z[k] for k in ("images","state","actions"))
    n = len(bank["rows"])
    if ((x.shape,s.shape,y.shape)!=((n,2,3,256,256),(n,14),(n,HORIZON,7)) or x.dtype!=np.uint8 or
            len(groups)<2 or n<6 or not (np.isfinite(s).all() and np.isfinite(y).all())):
        raise ValueError("Require every prefix on the original synchronized camera and actuator ABI")
    return x,s,y,groups,pins


def run(a):
    x,s,y,groups,pins = open_examples(a)
    stock = bearing.curriculum.whole.baseline.pinch.full
    previous,save = stock.wrist_flow,stock.save
    rng = np.random.default_rng(74271)
    gen = torch.Generator().manual_seed(74209)
    count = Counter()
    keys = sorted(groups)
    step = 0

    def learn(model,arm,rgb,state,text,actions):
        nonlocal step
        old,metric = previous(model,arm,rgb,state,text,actions)
        step += 1
        if step%12!=10:
            return old,metric
        k = step//12
        tree = keys[k%len(keys)]
        i = [int(rng.choice(groups[tree]))]
        sampled = sampled_actions(model,x[i],s[i],[PROMPT],gen)
        value = correction_loss(s[i],sampled,y[i],arm,AXIS)
        motion,_ = bearing.curriculum.whole.handoff_loss(arm,s[i],sampled,y[i])
        q = arm.joints(sampled.new_tensor(s[i,8:],dtype=torch.float32),sampled[:,:EXECUTE_STEPS])[:,-1,AXIS]
        clear = torch.minimum(q-arm.low[AXIS],arm.high[AXIS]-q)
        count[tree] += 1
        print(json.dumps(dict(step=step,fifth_axis_tree=tree,reserve_loss=float(value.detach()),
                              endpoint_margin_rad=float(clear[0].detach()))),flush=True)
        return old+.56*value+.26*motion,metric

    def signed(path,doc):
        if path.name=="protocol.json":
            if any(doc["inputs"][k]!=pins[k] for k in pins.keys() & doc["inputs"].keys()):
                raise ValueError("Fifth-axis training sources disagree with the previous curriculum")
            doc |= dict(inputs=doc["inputs"]|pins,physical_fifth_axis=SCHEMA,fifth_training_trees=keys,
                        no_new_runtime_fields=True)
        if path.name=="fit.json":
            require_hashes(pins)
            if set(count)!=set(keys) or min(count.values())<3:
                raise ValueError("Every certified original training tree needs multiple fifth-axis updates")
            doc["results"][TCP_AND_JOINTS] |= dict(physical_fifth_axis=SCHEMA,fifth_updates=dict(count))
        return save(path,doc)

    with patch.object(stock,"wrist_flow",learn),patch.object(stock,"save",signed):
        bearing.run(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","labels","fit","branch","shift-evidence","urdf","wrist","axis","joint4","local-pinch",
              "continuation","handoffs","direct","shifted-data","shifted-labels","pairs","camera-handoffs","fifth","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--visited",type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--steps",type=int,default=360)
    p.add_argument("--lr",type=float,default=5.e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    if a.steps<180 or a.lr<=0.:
        p.error("Use the complete physically verified action curriculum")
    torch.set_num_threads(2)
    run(a)
