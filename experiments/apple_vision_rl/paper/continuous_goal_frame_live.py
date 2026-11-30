"""Use the target-frame flow checkpoint in the exclusively model-driven Gazebo runner."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

from .. import continuous_joint_policy_wire as wire
from ..continuous_joint_observation import JointLayout, TCP_AND_JOINTS
from . import continuous_visual_prior_live as harness


MODULE = "experiments.apple_vision_rl.paper.continuous_goal_frame_live"
SCHEMA = "lite6-learned-target-frame-flow-v1"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    if "--checkpoint" in sys.argv[1:]:
        from .. import continuous_joint_actor
        from ..continuous_goal_frame import GOAL_FRAME, GoalFrameSmolVLA

        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--layout", type=lambda v: JointLayout.from_document(json.loads(v)), required=True)
        p.add_argument("--mode", choices=[TCP_AND_JOINTS], required=True)
        p.add_argument("--digest", required=True)
        a = p.parse_args()
        if GOAL_FRAME != SCHEMA:
            raise ValueError("Checkpoint runtime does not match its action contract")
        with patch.object(continuous_joint_actor, "JointStateSmolVLA", GoalFrameSmolVLA):
            wire.serve(a.checkpoint, a.digest, a.layout, a.mode)
    else:
        for name in ("reference", "bench", "fit", "fixed-plugin", "output"):
            p.add_argument("--" + name, type=lambda v: Path(v).resolve(), required=True)
        p.add_argument("--chunks", type=int, choices=range(1, 129), default=128, metavar="1..128")
        with (patch.object(harness, "MODULE", MODULE), patch.object(harness, "PRIOR", SCHEMA),
              patch.object(harness, "__file__", __file__)):
            harness.pilot(p.parse_args())
