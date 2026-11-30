"""Train the state and flow heads to use an independently measured wrist feature."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from . import train_native_wrist_reserve as wrist,train_paired_grasp_timing as paired
from .continuous_dataset import sha256
from .continuous_joint_observation import TCP_AND_JOINTS
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read
from .wrist_conditioned_native_actor import SCHEMA,WristConditionedNativeVLA


def run(a):
    optical = read(a.optical)
    # Preserve global context; the fixed crop did not offer reliable generalization.
    full = optical["results"]["full"]
    prior = Path(full["checkpoint"])
    base = read(a.fit)["results"][TCP_AND_JOINTS]
    origin=Path(base["weights"])
    if (optical["inputs"].get(str(prior))!=sha256(prior) or
            full["test"]["tree_mean_pair_order"]<.75 or base.get("wrist_readiness_context")):
        raise ValueError("Require an independently tested stock full-image wrist encoder and the original native VLA")
    pins=optical["inputs"]|fingerprints([a.optical,a.fit,prior,Path(__file__),
        Path(WristConditionedNativeVLA.condition.__code__.co_filename),Path(paired.__file__)])
    require_hashes(pins)
    original=wrist.save

    class InitializedWristContext(WristConditionedNativeVLA):
        def restore(self,path):
            if path==origin:
                self.bootstrap(origin,prior)
            else:
                super().restore(path)

    def store(path,doc):
        if path.name=="protocol.json":
            doc |= dict(inputs=doc["inputs"]|pins,wrist_readiness_context=SCHEMA,
                raw_observation_contract_unchanged=True)
        if path.name=="fit.json":
            require_hashes(pins)
            doc["results"][TCP_AND_JOINTS]["wrist_readiness_context"]=SCHEMA
        return original(path,doc)

    with (patch.object(wrist,"GroundedNativeJointVLA",InitializedWristContext),patch.object(wrist,"save",store)):
        paired.run(a)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("data","labels","fit","branch","shift-evidence","urdf","wrist","pairs","optical","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--steps",type=int,default=320)
    p.add_argument("--lr",type=float,default=1.2e-5)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a=p.parse_args()
    if a.steps<=0 or a.lr<=0.:
        p.error("A positive actual learning schedule is required")
    torch.set_num_threads(2)
    run(a)
