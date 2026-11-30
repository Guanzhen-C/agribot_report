"""Connect a real change in observation to a real change in the native VLA action."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import train_sampled_current_policy_handoffs as whole
from . import train_sampled_shifted_custody_mix as shift
from .build_actual_panorama_wrist_handoffs import SCHEMA as CAMERA_SCHEMA
from .build_native_shift_action_pairs import SCHEMA as PAIR_SCHEMA
from .continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_GAP_M
from .continuous_joint_observation import TCP_AND_JOINTS
from .fit_continuous_launch_balance import PROMPT
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read


SCHEMA = "native-vla-real-cross-view-prefix-learning-v1"
CAMERA_KINDS = ("measured_acquisition", "measured_hold_and_approach")


def enrolled(a):
    bank = read(a.pairs)
    manifest = a.data/"manifest.json"
    inputs = fingerprints([a.pairs,manifest,a.urdf,Path(__file__)])
    if bank["schema"]!=PAIR_SCHEMA or any(inputs[str(p)]!=bank["inputs"].get(str(p)) for p in (manifest,a.urdf)):
        raise ValueError("Measured action pairs must match the full task's original split and mounted plant")
    archive = Path(bank["arrays"])
    if str(archive) not in bank["inputs"]:
        raise ValueError("Require the originally signed RGB and action archive")
    inputs |= bank["inputs"]
    require_hashes(inputs)
    manifest = read(manifest)
    held = {r["tree"] for r in manifest["rows"] if r["split"]!="train"}
    train = {(r["site"],r["tree"]) for r in manifest["rows"] if r["split"]=="train"}
    groups = defaultdict(list)
    for i,r in enumerate(bank["pairs"]):
        if r["tree"] in held or (r["site"],r["tree"]) not in train or len(set(r["source_tapes"]))!=2:
            raise ValueError("Do not pair held trees, unrelated images, or repeated native movements")
        groups[r["tree"]].append(i)
    n=len(bank["pairs"])
    with np.load(archive,allow_pickle=False) as z:
        x,s,y = [z[k] for k in ("images","state","actions")]
    if (x.shape,s.shape,y.shape)!=((n,2,2,3,256,256),(n,2,14),(n,2,HORIZON,7)) or x.dtype!=np.uint8 or len(groups)<2:
        raise ValueError("Both physically distinct views and their actual native actions must be present")
    return x,s,y,dict(groups),inputs


def prefix(arm,state,actions):
    q = torch.as_tensor(state[:,8:],device=actions.device,dtype=torch.float32)
    p,_ = arm(arm.joints(q,actions[:,:EXECUTE_STEPS]))
    anchor,_ = arm(q)
    return p-anchor[:,None]


def pair_terms(measured,correct,alternate):
    # Relative early directions should respond to the panorama at identical state/noise.
    teacher_delta = measured[0]-measured[1]
    policy_delta = correct[0]-correct[1]
    native = F.smooth_l1_loss(policy_delta/.025,teacher_delta/.025,beta=.25)
    end = teacher_delta[-1]
    amplitude = torch.linalg.vector_norm(end)
    if not bool(amplitude>=.0119):
        raise ValueError("These actual recorded motions do not have a resolvable action contrast")
    effect = correct[:,-1]-alternate[:,-1]
    progress = (effect*(end/amplitude)).sum(-1)*end.new_tensor([1.,-1.])/amplitude
    contrast = F.relu(.30-progress).square().mean()
    return native,contrast,progress.mean()


def differential(model,arm,images,state,actions,seed):
    good = whole.baseline.same_noise_pair(model,images,state,seed)
    exchanged = images.copy()
    exchanged[:,1] = images[::-1,1]
    alternative = whole.baseline.same_noise_pair(model,exchanged,state,seed)
    known = torch.as_tensor(actions,device=good.device,dtype=torch.float32)
    d0,d1,d2 = (prefix(arm,state,x) for x in (known,good,alternative))
    relative,causal,response = pair_terms(d0,d1,d2)
    correct,_ = whole.handoff_loss(arm,state,good,actions)
    return .56*relative+.40*causal+.72*correct,dict(relative=relative,causal=causal,response=response)


def observed_camera_bank(a):
    bank = read(a.camera_handoffs)
    manifest_path = a.data/"manifest.json"
    required = fingerprints([manifest_path, a.urdf])
    archive = Path(bank["arrays"])
    if (bank["schema"] != CAMERA_SCHEMA or str(archive) not in bank["inputs"] or
            any(bank["inputs"].get(p) != digest for p,digest in required.items())):
        raise ValueError("Measured camera handoffs must match the frozen orchard split and camera mount")
    pins = bank["inputs"] | fingerprints([a.camera_handoffs])
    require_hashes(pins)
    manifest = read(manifest_path)["rows"]
    train = {(r["site"],r["tree"]) for r in manifest if r["split"] == "train"}
    held = {r["tree"] for r in manifest if r["split"] != "train"}
    groups = {kind:defaultdict(list) for kind in CAMERA_KINDS}
    seen = set()
    for i,r in enumerate(bank["rows"]):
        key = (r["recording"],r["stamp_ns"])
        if (key in seen or r["tree"] in held or (r["site"],r["tree"]) not in train or
                r["kind"] not in groups):
            raise ValueError("Repeated or independent-test footage cannot supervise camera handoffs")
        seen.add(key)
        groups[r["kind"]][r["tree"]].append(i)
    with np.load(archive,allow_pickle=False) as z:
        x,s,y = (z[k] for k in ("images","state","actions"))
    n = len(seen)
    if ((x.shape,s.shape,y.shape) != ((n,2,3,256,256),(n,14),(n,HORIZON,7)) or x.dtype != np.uint8 or
            not np.isfinite(s).all() or not np.isfinite(y).all() or (s[:,7]<.82*MAX_GAP_M).any() or
            any(len(pool)<3 or sum(map(len,pool.values()))<6 for pool in groups.values())):
        raise ValueError("Require both actual camera transitions with open jaws across distinct training trees")
    return x,s,y,groups,pins


def keep_open_loss(generated):
    # Aperture is absolute even though the other six channels are deltas.
    aperture = (generated[:,:EXECUTE_STEPS,6]+1.)*.5
    return F.relu(.82-aperture).square().mean()


def run(a):
    x,s,y,groups,pins = enrolled(a)
    camera = observed_camera_bank(a) if a.camera_handoffs else None
    if camera:
        cx,cs,cy,pools,camera_pins = camera
        if any(pins[k] != camera_pins[k] for k in pins.keys() & camera_pins.keys()):
            raise ValueError("Camera handoff and native motion signatures conflict")
        pins |= camera_pins
    stock = whole.baseline.pinch.full
    old,write = stock.wrist_flow,stock.save
    rng = np.random.default_rng(69322)
    camera_rng = np.random.default_rng(71213)
    camera_noise = torch.Generator().manual_seed(71233)
    n = 0
    counts = Counter()
    camera_counts = {kind:Counter() for kind in CAMERA_KINDS}
    keys = sorted(groups)

    def learn(model,arm,images,state,text,actions):
        nonlocal n
        loss,grade = old(model,arm,images,state,text,actions)
        n += 1
        if camera and n%12==7:
            for kind in CAMERA_KINDS:
                names = sorted(pools[kind])
                tree = names[(n//12)%len(names)]
                row = [int(camera_rng.choice(pools[kind][tree]))]
                sample = whole.baseline.reserve.sampled_actions(model,cx[row],cs[row],[PROMPT],camera_noise)
                imitation,_ = whole.handoff_loss(arm,cs[row],sample,cy[row])
                aperture = keep_open_loss(sample)
                loss = loss+.43*imitation+.36*aperture
                camera_counts[kind][tree] += 1
                print(json.dumps(dict(step=n,camera_handoff=kind,tree=tree,imitation=float(imitation.detach()),
                                      keep_open=float(aperture.detach()))),flush=True)
        if n%18!=6:
            return loss,grade
        tree = keys[(n//18)%len(keys)]
        row = rng.choice(groups[tree])
        value,raw = differential(model,arm,x[row],s[row],y[row],int(rng.integers(2**31)))
        counts[tree]+=1
        print(json.dumps(dict(step=n,motion_pair_tree=tree,value=float(value.detach()),
                    **{k:float(v.detach()) for k,v in raw.items()})),flush=True)
        return loss+.72*value,grade

    def verify(path,result):
        if path.name=="protocol.json":
            result |= dict(inputs=result["inputs"]|pins,native_cross_view=SCHEMA,source_pairs=len(x),
                           source_trees=keys,deployment_requires_no_additional_fields=True)
            if camera:
                result |= dict(actual_camera_handoffs=CAMERA_SCHEMA,actual_camera_windows=len(cx))
        if path.name=="fit.json":
            require_hashes(pins)
            if set(counts)!=set(keys) or min(counts.values())<2:
                raise ValueError("Not enough real visual-action updates on all independent training trees")
            entry = result["results"][TCP_AND_JOINTS]
            entry |= dict(native_cross_view=SCHEMA,motion_pair_updates=dict(counts))
            if camera:
                if any(set(camera_counts[kind])!=set(pools[kind]) or min(camera_counts[kind].values())<2
                       for kind in CAMERA_KINDS):
                    raise ValueError("Both measured camera transitions must receive training updates on every enrolled tree")
                entry |= dict(actual_camera_handoffs=CAMERA_SCHEMA,camera_updates=camera_counts)
        return write(path,result)

    with patch.object(stock,"wrist_flow",learn),patch.object(stock,"save",verify):
        shift.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","labels","fit","branch","shift-evidence","urdf","wrist","axis","joint4","local-pinch",
              "continuation","handoffs","direct","shifted-data","shifted-labels","pairs","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--visited",type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--camera-handoffs",type=lambda s:Path(s).resolve())
    p.add_argument("--steps",type=int,default=360)
    p.add_argument("--lr",type=float,default=5.e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    if a.steps<108 or a.lr<=0.:
        p.error("Run the unchanged full custody curriculum as well as both real view pair directions")
    torch.set_num_threads(2)
    run(a)
