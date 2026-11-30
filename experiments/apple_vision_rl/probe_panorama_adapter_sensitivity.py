"""Ablate only the frozen panorama feature's additive token on real archived inputs."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch

from . import probe_held_wrist_camera_acquisition as camera
from .paper.approach_capture import fingerprints, require_hashes
from .wrist_conditioned_native_actor import WristConditionedNativeVLA


def run(a):
    a.before = a.after = a.fit
    a.source_snapshot = []
    save = camera.stock.save

    class PairedActor(WristConditionedNativeVLA):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.restored = 0

        def restore(self,path):
            super().restore(path)
            self.restored += 1
            if self.restored==2:
                self.adapter.register_forward_hook(lambda _model,_inp,value:torch.zeros_like(value))
            elif self.restored!=1:
                raise RuntimeError("Expected exactly the stock and panorama-token-only ablation passes")

    def signed(path,doc):
        if set(doc["results"])!={"before","after"}:
            raise ValueError("Require two matched uses of one exact VLA checkpoint")
        doc |= dict(inputs=doc["inputs"]|fingerprints([Path(__file__)]),
                    variants={"before":"unaltered VLA", "after":"zero only the panorama feature's additive token"},
                    ablation="Both actual images, original wrist condition, joint feedback, instruction and noise are unchanged. "
                             "The evaluator alone sees the independent orchard geometry.")
        require_hashes(doc["inputs"])
        return save(path,doc)

    with (patch.object(camera.stock,"WristConditionedNativeVLA",PairedActor),patch.object(camera.stock,"save",signed)):
        camera.run(a)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("alignment","route","training","urdf","fit","visibility","aperture","wood","canopy","output"):
        parser.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    torch.set_num_threads(2)
    run(parser.parse_args())
