"""Keep full-task supervision while adding physically witnessed local alignment."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from . import train_native_local_pinch_contrasts as local
from . import train_sampled_current_policy_handoffs as complete
from .continuous_chunk import HORIZON
from .continuous_joint_observation import TCP_AND_JOINTS
from .paper.approach_capture import fingerprints, require_hashes
from .paper.export_observed_alignment_before_carry import SCHEMA as PARTIAL
from .paper.joint_stations import read


SCHEMA = "full-native-handoff-with-witnessed-direct-alignment-v1"


def enroll(a):
    before = read(a.direct)
    if (before["schema"] != PARTIAL or before["actual_stem_grip"] is not True or
            before["actual_stem_detachment"] is not True or before["complete_custody"] is not False or
            before["standalone_training_admission"] is not False or
            read(a.handoffs)["approved"] is not True):
        raise ValueError("Partial alignment cannot substitute for an independently verified full task")
    manifest = a.data/"manifest.json"
    own = fingerprints([a.direct,manifest,a.urdf,Path(__file__)])
    doc = read(manifest)
    train = {(r["site"],r["tree"]) for r in doc["rows"] if r["split"]=="train"}
    held = {r["tree"] for r in doc["rows"] if r["split"]!="train"}
    arrays = Path(before["arrays"])
    reported = before["inputs"]
    if any(reported.get(str(p)) != own[str(p)] for p in (manifest,a.urdf)) or str(arrays) not in reported:
        raise ValueError("Require exact screenshot, joint feedback and native stock mount provenance")
    pins = reported | own
    require_hashes(pins)
    with np.load(arrays,allow_pickle=False) as raw:
        images,state,actions = [raw[k] for k in ("images","state","actions")]
    rows = before["rows"]
    n = len(rows)
    if ((images.shape,state.shape,actions.shape) != ((n,2,3,256,256),(n,14),(n,HORIZON,7)) or
            images.dtype != np.uint8):
        raise ValueError("Invalid original camera or native action dimensions")
    experimental = {r["tree"] for r in rows}
    if len(experimental)!=1 or any(r["tree"] in held or (r["site"],r["tree"]) not in train for r in rows):
        raise ValueError("Local partial supervision must stay on its measured training tree")
    phases = [[i for i,r in enumerate(rows) if r["kind"]==kind] for kind in local.pinch.GROUPS]
    if len(phases[0])<8 or not phases[1]:
        raise ValueError("Require a genuine direct alignment and a real closing movement")
    rotations = Rotation.from_quat([r["reference_rotation_xyzw"] for r in rows]).as_matrix()
    old = local.register(a)
    if len(experimental | set(old[5])) < 4:
        raise ValueError("Do not train direct alignment on one tree")
    for k in pins.keys() & old[-1].keys():
        if pins[k] != old[-1][k]:
            raise ValueError("Local recordings disagree about their physical source")
    return (images,state,actions,rotations,phases),old,pins|old[-1]


def run(a):
    direct, old_bank, inputs = enroll(a)
    stock = local.pinch.full
    normal,save = stock.wrist_flow,stock.save
    rng = np.random.default_rng(67220)
    steps, count, new_count = 0,0,0

    def learn(model, arm, images, state, text, actions):
        nonlocal steps,count,new_count
        regular, measured = normal(model,arm,images,state,text,actions)
        steps += 1
        if steps%12!=3:
            return regular,measured
        primary = count%4==0
        if primary:
            x,s,y,axes,groups = direct
        else:
            x,s,y,axes,groups,trees,_ = old_bank
            tree = rng.choice(trees)
            groups = [groups[k][tree] for k in local.pinch.GROUPS]
        pair = [rng.choice(p) for p in groups]
        candidates = complete.baseline.same_noise_pair(model,x[pair],s[pair],int(rng.integers(2**31)))
        loss,(_progress,rotation,jaw) = complete.baseline.physical_loss(arm,s[pair],candidates,y[pair],axes[pair])
        count += 1
        new_count += int(primary)
        if count==1 or count%5==0:
            print(json.dumps(dict(local_alignment_step=steps, partial_training_tree=primary,
                rotation=float(rotation.detach()),aperture=float(jaw.detach()))),flush=True)
        return regular+.62*loss,measured

    def certify(path,doc):
        if path.name=="protocol.json":
            doc |= dict(inputs=doc["inputs"]|inputs, observed_direct_alignment=SCHEMA,
                        partial_clip_not_full_task=True, independent_full_task_preserved=True)
        if path.name=="fit.json":
            require_hashes(inputs)
            if not 0<new_count<count:
                raise ValueError("A mixed verified curriculum must actually have trained")
            doc["results"][TCP_AND_JOINTS] |= dict(observed_direct_alignment=SCHEMA,
                direct_alignment_updates=count,new_partial_updates=new_count)
        return save(path,doc)

    with patch.object(stock,"wrist_flow",learn),patch.object(stock,"save",certify):
        complete.run(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","labels","fit","branch","shift-evidence","urdf","wrist","axis","joint4",
              "local-pinch","continuation","handoffs","direct","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--visited",type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--steps",type=int,default=360)
    p.add_argument("--lr",type=float,default=5.e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    if a.steps<36 or a.lr<=0.:
        p.error("Require both sources and all original native phases")
    torch.set_num_threads(2)
    run(a)
