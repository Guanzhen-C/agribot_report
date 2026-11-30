"""Serve the wrist-conditioned VLA with the unchanged native causal action protocol."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

from . import native_joint_policy_wire as stock
from .continuous_joint_observation import JointLayout


CONTEXT_SCHEMA="native-vla-full-wrist-readiness-context-v1"
NATIVE_CONNECT=stock.connect


@contextmanager
def connect(weights,log,digest,layout,urdf):
    with patch.object(stock,"__name__",__name__):
        with NATIVE_CONNECT(weights,log,digest,layout,urdf) as actor:
            yield actor


if __name__=="__main__":
    from . import native_joint_actor
    from .wrist_conditioned_native_actor import SCHEMA,WristConditionedNativeVLA

    if SCHEMA!=CONTEXT_SCHEMA:
        raise RuntimeError("Wrist model and command transport disagree on the model schema")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--urdf",type=Path,required=True)
    p.add_argument("--digest",required=True)
    p.add_argument("--layout",type=lambda s:JointLayout.from_document(json.loads(s)),required=True)
    with patch.object(native_joint_actor,"NativeJointSmolVLA",WristConditionedNativeVLA):
        stock.serve(p.parse_args())
