"""Retest image-feature VLA with the original physical simulator and actuator checks."""

import argparse
from pathlib import Path
from unittest.mock import patch

from .. import continuous_wrist_contact_wire as wire
from ..continuous_joint_observation import TCP_AND_JOINTS
from . import continuous_sim_collision_probe as diagnostics
from . import continuous_joint_live as joint
from .approach_capture import fingerprints


def run(args):
    save = joint.live.save

    def protocol(path, obj):
        if path.name=="protocol.json":
            obj |= dict(wrist_feature_source="Internal learned feature from the measured wrist RGB already on the wire",
                        original_arm_output_preserved=True, inputs=obj["inputs"]|fingerprints([
                            Path(__file__), Path(wire.__file__).with_name("continuous_wrist_contact_actor.py")]))
        return save(path,obj)

    args.collision_mode = diagnostics.ENFORCE
    with patch.object(joint,"wire",wire), patch.object(joint.live,"save",protocol):
        diagnostics.run(args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("reference","bench","fit","fixed-plugin","output"):
        p.add_argument("--"+n,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--mode",choices=(TCP_AND_JOINTS,),required=True)
    p.add_argument("--chunks",type=int,choices=range(1,129),default=128)
    run(p.parse_args())
