"""Reuse the same complete held closure assay with the added optical evidence token."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from . import probe_held_grasp_timing as stock
from .continuous_dataset import sha256
from .continuous_joint_observation import TCP_AND_JOINTS
from .paper.approach_capture import fingerprints,require_hashes
from .paper.joint_stations import read
from .wrist_conditioned_native_actor import SCHEMA,WristConditionedNativeVLA


def run(a):
    original=Path(read(a.before)["results"][TCP_AND_JOINTS]["weights"])
    actual=read(a.after)["results"][TCP_AND_JOINTS]
    optical=read(a.optical)
    art=Path(optical["results"]["full"]["checkpoint"])
    if actual.get("wrist_readiness_context")!=SCHEMA or optical["inputs"].get(str(art))!=sha256(art):
        raise ValueError("Only the measured wrist-feature flow checkpoint may be compared here")
    pins=optical["inputs"]|fingerprints([a.optical,Path(__file__)])
    require_hashes(pins)
    previous=stock.save

    class CompareContext(WristConditionedNativeVLA):
        def restore(self,path):
            if path==original:
                self.bootstrap(original,art)
            else:
                super().restore(path)

    def publish(path,doc):
        require_hashes(pins)
        return previous(path,doc|dict(added_wrist_before=False,added_wrist_after=True,inputs=doc["inputs"]|pins))

    with patch.object(stock,"GroundedNativeJointVLA",CompareContext),patch.object(stock,"save",publish):
        stock.run(a)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("held","missed","reference","training","urdf","before","after","optical","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--site",required=True)
    p.add_argument("--tree",type=int,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    torch.set_num_threads(2)
    run(p.parse_args())
