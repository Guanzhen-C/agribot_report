"""Run the learned camera adapter inside the same coordinate-free policy process."""

import argparse
import json
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch

from . import native_joint_policy_wire as stock
from .continuous_joint_observation import JointLayout


NATIVE_CONNECT = stock.connect


@contextmanager
def connect(weights,log,digest,layout,urdf):
    with patch.object(stock,"__name__",__name__):
        with NATIVE_CONNECT(weights,log,digest,layout,urdf) as actor:
            yield actor


if __name__=="__main__":
    from . import native_joint_actor
    from .grounded_native_joint_actor import GroundedNativeJointVLA

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--urdf",type=Path,required=True)
    p.add_argument("--digest",required=True)
    p.add_argument("--layout",type=lambda s:JointLayout.from_document(json.loads(s)),required=True)
    args = p.parse_args()
    with patch.object(native_joint_actor,"NativeJointSmolVLA",GroundedNativeJointVLA):
        stock.serve(args)
