"""Execute the new learned-prior SmolVLA in the original isolated Gazebo trial."""

import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

from .. import continuous_joint_policy_wire as wire
from ..continuous_joint_observation import JointLayout, TCP_AND_JOINTS


MODULE = "experiments.apple_vision_rl.paper.continuous_visual_prior_live"
PRIOR = "lite6-learned-rgb-goal-action-prior-v1"


def pilot(args):
    from . import continuous_joint_live as joint, continuous_orchard_live as live
    from .approach_capture import fingerprints, require_hashes
    from .joint_stations import read

    fit = read(args.fit)
    require_hashes(fit["pins"])
    if fit["results"][TCP_AND_JOINTS]["prior"] != PRIOR:
        raise ValueError("Refuse any fallback to a different actor")
    args.mode = TCP_AND_JOINTS
    emit = live.save

    def record(path, data):
        if path.name == "protocol.json":
            data |= dict(trajectory_generator=PRIOR, action_owner="SmolVLA for all manipulator phases",
                         state_scope="Dual RGB, measured TCP/jaw/joints and language only",
                         inputs=data["inputs"] | fingerprints([Path(__file__)]))
        return emit(path, data)

    with patch.object(wire, "__name__", MODULE), patch.object(live, "save", record):
        joint.run(args)


def worker(args):
    from .. import continuous_joint_actor
    from ..continuous_visual_prior import PRIOR_SCHEMA, PriorSmolVLA

    if PRIOR != PRIOR_SCHEMA:
        raise ValueError("The worker and execution protocol must identify the exact same network")
    with patch.object(continuous_joint_actor, "JointStateSmolVLA", PriorSmolVLA):
        wire.serve(args.checkpoint, args.digest, args.layout, args.mode)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    if "--checkpoint" in sys.argv[1:]:
        p.add_argument("--checkpoint", type=Path, required=True)
        p.add_argument("--digest", required=True)
        p.add_argument("--layout", type=lambda v: JointLayout.from_document(json.loads(v)), required=True)
        p.add_argument("--mode", choices=[TCP_AND_JOINTS], required=True)
        worker(p.parse_args())
    else:
        for name in ("reference", "bench", "fit", "fixed-plugin", "output"):
            p.add_argument("--" + name, type=lambda v: Path(v).resolve(), required=True)
        p.add_argument("--chunks", type=int, choices=range(1, 129), default=128, metavar="1..128")
        pilot(p.parse_args())
