"""Train the native VLA on the measured open-jaw translation after reorientation."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import train_native_orthogonal_pinch_recovery as recovery
from .continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_GAP_M
from .continuous_joint_observation import TCP_AND_JOINTS
from .export_verified_post_turn_approach import PHYSICAL, SCHEMA as EVIDENCE
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read


SCHEMA = "native-vla-measured-post-turn-open-advance-v1"


def bank(a):
    d = read(a.post_turn)
    manifest = a.data/"manifest.json"
    required = fingerprints([manifest,a.urdf])
    pins = d["inputs"]|fingerprints([a.post_turn,Path(__file__)])
    if (d["schema"]!=EVIDENCE or d["arrays"] not in pins or
            any(d["inputs"].get(k)!=v for k,v in required.items())):
        raise ValueError("Require the same signed original post-turn tapes, unchanged arm and optical layout")
    require_hashes(pins)
    roster = read(manifest)["rows"]
    train = {(r["site"],r["tree"]) for r in roster if r["split"]=="train"}
    held = {r["tree"] for r in roster if r["split"]!="train"}
    roles = {"outer":defaultdict(list),"inner":defaultdict(list)}
    seen, receipts = set(),{}
    for i,r in enumerate(d["rows"]):
        stamp = r["proof"],r["time_ns"]
        if (stamp in seen or r["proof"] not in pins or (r["site"],r["tree"]) not in train or r["tree"] in held or
                not (r["panorama_support"] or r["wrist_support"]) or r["distance_before_m"]-r["distance_after_m"]<.002):
            raise ValueError("Refuse repeated, held, unsigned or unsupported motor windows")
        if r["proof"] not in receipts:
            receipts[r["proof"]] = read(Path(r["proof"]))
        proof = receipts[r["proof"]]
        if (proof["tree"]!=r["tree"] or proof["site"]!=r["site"] or len(proof["tray_witnesses"])!=5 or
                proof["large_open_pinch"]["schema"]!=PHYSICAL or
                r["time_ns"]<proof["large_open_pinch"]["recovered_ns"]):
            raise ValueError("Every motor window must follow the physical turn of the same fruit and tree")
        roles[r["band"]][r["tree"]].append(i)
        seen.add(stamp)
    with np.load(d["arrays"],allow_pickle=False) as archive:
        x,s,y,finish = (archive[k] for k in ("images","state","actions","measured_endpoint_m"))
    n = len(seen)
    if ((x.shape,s.shape,y.shape,finish.shape)!=((n,2,3,256,256),(n,14),(n,HORIZON,7),(n,3)) or x.dtype!=np.uint8 or
            any(not np.isfinite(v).all() for v in (s,y,finish)) or (s[:,7]<.82*MAX_GAP_M).any() or
            ((1.+y[:,:EXECUTE_STEPS,6])*.5<.81999).any() or
            (np.linalg.norm(finish-s[:,:3],axis=1)<.002-1.e-7).any()):
        raise ValueError("Require measured open-aperture and translation on the unchanged native ABI")
    trees = sorted(t for t in roles["outer"].keys()&roles["inner"].keys()
                   if min(len(role[t]) for role in roles.values())>=2)
    if len(trees)<3:
        raise ValueError(f"Need outer and inner post-turn advances on at least three registered trees; found {trees}")
    return x,s,y,finish,roles,trees,pins


def prefix_loss(arm, state, generated, teacher, measured_finish):
    full = recovery.full
    curriculum = full.base.bearing.curriculum
    native = generated.new_tensor(state[:,8:],dtype=torch.float32)
    start,_ = arm(native)
    trace,_ = arm(arm.joints(native,generated[:,:EXECUTE_STEPS]))
    value,fraction = full.progress_loss(trace.new_tensor(state[:,:3]),trace.new_tensor(measured_finish),start,trace[:,-1])
    imitation,_ = curriculum.whole.handoff_loss(arm,state,generated,teacher)
    aperture = curriculum.keep_open_loss(generated)
    return .62*value+.34*imitation+.20*aperture,fraction


def run(a):
    x,s,y,finish,roles,trees,pins = bank(a)
    stock = recovery.sampled.pinch.full
    original,save = stock.wrist_flow,stock.save
    rng = np.random.default_rng(78674)
    count = Counter()
    step = 0

    def learn(model, arm, frames, measured, words, labels):
        nonlocal step
        loss,metrics = original(model,arm,frames,measured,words,labels)
        step += 1
        if step%18!=8:
            return loss,metrics
        tree = trees[(step//18)%len(trees)]
        ids = [int(rng.choice(r[tree])) for r in roles.values()]
        proposal = recovery.sampled.same_noise_pair(model,x[ids],s[ids],int(rng.integers(2**31)))
        additional,fraction = prefix_loss(arm,s[ids],proposal,y[ids],finish[ids])
        count[tree] += 1
        print(json.dumps(dict(step=step,post_turn_advance_tree=tree,loss=float(additional.detach()),
                              outer_inner_signed_fraction=fraction.detach().cpu().tolist())),flush=True)
        return loss+additional,metrics

    def sealed(path,doc):
        if path.name=="protocol.json":
            if any(pins[k]!=doc["inputs"][k] for k in pins.keys()&doc["inputs"].keys()):
                raise ValueError("The original complete curriculum disagrees with post-turn sources")
            doc |= dict(inputs=doc["inputs"]|pins,post_turn_advance=SCHEMA,post_turn_trees=trees,
                        measured_endpoint_training_only=True)
        if path.name=="fit.json":
            require_hashes(pins)
            if set(count)!=set(trees) or min(count.values())<3:
                raise ValueError("No checkpoint without effective training on all signed trees")
            doc["results"][TCP_AND_JOINTS] |= dict(post_turn_advance=SCHEMA,post_turn_advance_updates=count)
        return save(path,doc)

    with patch.object(stock,"wrist_flow",learn),patch.object(stock,"save",sealed):
        recovery.run(a)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data","labels","fit","branch","shift-evidence","urdf","wrist","axis","joint4","local-pinch",
              "continuation","handoffs","direct","shifted-data","shifted-labels","pairs","camera-handoffs","fifth",
              "stem-progress","large-pinch","post-turn","output"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--visited",type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--steps",type=int,default=360)
    p.add_argument("--lr",type=float,default=4.e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    if a.steps<360 or a.lr<=0.:
        p.error("Preserve the complete action curriculum and enough updates on every new tree")
    torch.set_num_threads(2)
    run(a)
