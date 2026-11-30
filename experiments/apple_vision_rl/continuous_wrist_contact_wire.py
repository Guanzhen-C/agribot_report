"""Run the experimental VLA over the unchanged, coordinate-free local sensor wire."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

from . import continuous_joint_policy_wire as original
from .continuous_joint_observation import JointLayout, TCP_AND_JOINTS


@contextmanager
def connect(checkpoint,log,digest,layout,mode):
    if mode != TCP_AND_JOINTS:
        raise ValueError("The experimental worker uses the same measured-state wire only")
    # The stock transport launches its worker by module name and otherwise stays unchanged.
    with patch.object(original,"__name__",__name__):
        with original.connect(checkpoint,log,digest,layout,mode) as predict:
            yield predict


def serve(checkpoint,digest,layout,mode):
    from . import continuous_joint_actor as actor_module
    from .continuous_wrist_contact_actor import WristContactSmolVLA

    with patch.object(actor_module,"JointStateSmolVLA",WristContactSmolVLA):
        original.serve(checkpoint,digest,layout,mode)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--digest",required=True)
    p.add_argument("--layout",type=lambda s:JointLayout.from_document(json.loads(s)),required=True)
    p.add_argument("--mode",choices=(TCP_AND_JOINTS,),required=True)
    a = p.parse_args()
    serve(a.checkpoint,a.digest,a.layout,a.mode)
