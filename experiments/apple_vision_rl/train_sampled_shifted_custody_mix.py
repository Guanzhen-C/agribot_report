"""Train the same full native VLA with additional witnessed displaced-station custody."""

import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from . import train_sampled_current_policy_handoffs as whole
from . import train_sampled_direct_alignment_mix as direct
from .continuous_chunk import EXECUTE_STEPS, HORIZON, MAX_GAP_M
from .continuous_joint_observation import TCP_AND_JOINTS
from .continuous_rgb_targets import sized_rgb
from .native_joint_chunk import SCHEMA as NATIVE
from .orchard_overview_panorama import SCOPE, document
from .paper.approach_capture import fingerprints, require_hashes
from .paper.joint_stations import read


SCHEMA = "same-native-vla-with-measured-displaced-full-custody-v1"
STAGES = ("approach", "close", "twist", "carry", "open", "return")


def moving(state, actions, stage):
    if stage in ("close","open"):
        gap = (actions[:EXECUTE_STEPS,6]+1.)*.5*MAX_GAP_M
        return ((state[7]-gap.min()) if stage=="close" else (gap.max()-state[7])) >= .0004
    return np.max(np.abs(np.cumsum(actions[:EXECUTE_STEPS,:6],axis=0)))>=.06


def bank(a):
    manifest = a.shifted_data/"manifest.json"
    past = a.data/"manifest.json"
    receipts = a.shifted_data/"panorama_admission.json"
    portable, earlier, admitted, labels = map(read,(manifest,past,receipts,a.shifted_labels))
    evidence = admitted["inputs"], labels["inputs"]
    if (labels["schema"]!=NATIVE or Path(labels["source_manifest"])!=manifest or
            not labels.get("jaw_release_projection") or portable.get("overview_panorama")!=document() or
            portable["layout"]!=earlier["layout"] or
            any(evidence[0][p]!=evidence[1][p] for p in evidence[0].keys()&evidence[1].keys())):
        raise ValueError("Require compatible approved physical, camera, plant and native release data")
    pins = evidence[0]|evidence[1]|fingerprints([manifest,past,receipts,a.shifted_labels,a.urdf,Path(__file__)])
    pins |= {str(a.shifted_data/p):h for p,h in portable["bundles"].items()}
    require_hashes(pins)
    held = {r["tree"] for r in earlier["rows"] if r["split"]!="train"}
    train = {(r["site"],r["tree"]) for r in earlier["rows"] if r["split"]=="train"}
    previous_tapes = {r["tape"] for r in earlier["rows"]}
    fresh = [r for r in admitted["pose_shift_recordings"] if r["recording"] not in previous_tapes]
    if len(fresh)!=1:
        raise ValueError("This comparison admits exactly one genuinely new verified displaced recording")
    run = fresh[0]
    proof = Path(run["proof"])
    receipt = read(proof)
    if (run["tree"] in held or (run["site"],run["tree"]) not in train or receipt["site"]!=run["site"] or
            receipt["offset"]==[0.,0.,0.] or len(receipt["tray_witnesses"])!=5 or
            Path(receipt["episode"])!=Path(run["recording"]) or receipt["complete_route"] is not False):
        raise ValueError("The additional view must have independently witnessed same-fruit custody and stow")
    require_hashes(receipt["signed"])
    with np.load(a.shifted_data/"actions.npz",allow_pickle=False) as raw, np.load(labels["arrays"],allow_pickle=False) as native:
        states, offsets = raw["state"],raw["offsets"]
        commands, eligible = native["labels"],native["eligible"]
    n = len(portable["rows"])
    if (states.shape,commands.shape,eligible.shape,offsets.shape)!=((n,14),(n,HORIZON,7),(n,),(n,2,2)):
        raise ValueError("Require exact measured and motor target dimensions")
    groups = defaultdict(list)
    for i,row in enumerate(portable["rows"]):
        if not eligible[i] or row["tape"]!=run["recording"]:
            continue
        if row["split"]!="train" or (row["site"],row["tree"])!=(run["site"],run["tree"]) or row["scope"]!=SCOPE:
            raise ValueError("Invalid view or duplicate held tree in supplemental movement")
        phase = {"launch":"approach","curved_approach":"approach"}.get(row["stage"],row["stage"])
        if phase in STAGES and moving(states[i],commands[i],phase):
            groups[phase].append(i)
    if set(groups)!=set(STAGES) or min(map(len,groups.values()))<2:
        raise ValueError(f"Require active measured commands in all phases: {dict((k,len(v)) for k,v in groups.items())}")
    indices = sorted({i for v in groups.values() for i in v})
    ordered = {i:n for n,i in enumerate(indices)}
    groups = {k:np.array([ordered[i] for i in v]) for k,v in groups.items()}
    images = np.empty((len(indices),2,3,256,256),dtype=np.uint8)
    with (a.shifted_data/"camera_jpeg.bin").open("rb") as stream:
        for n,i in enumerate(indices):
            for k,(pos,width) in enumerate(offsets[i]):
                stream.seek(int(pos))
                with Image.open(BytesIO(stream.read(int(width)))) as frame:
                    rgb = np.asarray(frame.convert("RGB"))
                    images[n,k] = sized_rgb(rgb) if k==0 else rgb.transpose(2,0,1)
    require_hashes(pins)
    return images, states[indices], commands[indices], groups, pins|fingerprints([proof]), run


def run(a):
    images, state, actions, groups, pins, source = bank(a)
    stock = whole.baseline.pinch.full
    base, write = stock.wrist_flow, stock.save
    rng = np.random.default_rng(68603)
    noise = torch.Generator().manual_seed(68607)
    seen = Counter()
    calls = 0

    def learn(model, arm, x, q, text, u):
        nonlocal calls
        loss, grade = base(model,arm,x,q,text,u)
        calls += 1
        if calls%15!=11:
            return loss,grade
        phase = STAGES[(calls//15)%len(STAGES)]
        use = rng.choice(groups[phase],2,replace=False)
        policy = whole.baseline.reserve.sampled_actions(model,images[use],state[use],[whole.PROMPT]*len(use),noise)
        value, components = whole.handoff_loss(arm,state[use],policy,actions[use])
        seen[phase] += 1
        print(json.dumps(dict(step=calls,shifted_teacher_stage=phase,loss=float(value.detach()),
            **{k:float(v.detach()) for k,v in components.items()})),flush=True)
        return loss+.60*value,grade

    def certify(file, result):
        if file.name=="protocol.json":
            result |= dict(inputs=result["inputs"]|pins, shifted_full_custody=SCHEMA,
                           shifted_site=source["site"], shifted_active={k:len(v) for k,v in groups.items()})
        if file.name=="fit.json":
            require_hashes(pins)
            if set(seen)!=set(STAGES):
                raise ValueError("No complete displaced demonstration update was performed")
            result["results"][TCP_AND_JOINTS] |= dict(shifted_full_custody=SCHEMA, shifted_updates=dict(seen),
                                                      shifted_site=source["site"])
        return write(file,result)

    with patch.object(stock,"wrist_flow",learn), patch.object(stock,"save",certify):
        direct.run(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data","labels","fit","branch","shift-evidence","urdf","wrist","axis","joint4","local-pinch",
                "continuation","handoffs","direct","output","shifted-data","shifted-labels"):
        p.add_argument("--"+arg,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--visited",type=lambda s:Path(s).resolve(),action="append",required=True)
    p.add_argument("--steps",type=int,default=360)
    p.add_argument("--lr",type=float,default=5.e-6)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a = p.parse_args()
    if a.steps<90 or a.lr<=0.:
        p.error("Require full repeated optimization with the original and displaced data")
    torch.set_num_threads(2)
    run(a)
