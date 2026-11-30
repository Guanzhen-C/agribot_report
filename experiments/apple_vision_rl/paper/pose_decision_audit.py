"""Diagnose a VLA phase error by swapping archived input modalities only."""

import argparse
import base64
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from task_vla_wire import Action, INSTRUCTIONS, RESEARCH_SCHEMA, STATE_DIMS, VIEW_SHAPE
from vla_wire import connect_vla
from .catalog import file_hash
from .joint_stations import save


def data(path):
    with np.load(path, allow_pickle=False) as sample:
        views, state = sample["views"], sample["state"]
        if views.shape != VIEW_SHAPE or state.shape != (STATE_DIMS[RESEARCH_SCHEMA],) or not np.isfinite(state).all():
            raise ValueError("Use captured whole-task mirrored SELECT inputs")
        if np.any(state[20:24] != 0.):
            raise ValueError("Only compare raw unselected observations")
        return views, state


def inputs(views, state, reference, ref_state):
    # The counterfactual feedback is deliberately never returned to the robot.
    modified_pose, modified_wrist = state.copy(), state.copy()
    modified_pose[2:20], modified_pose[-2] = ref_state[2:20], ref_state[-2]
    mixed_view = views.copy()
    mixed_view[:2] = reference[:2]
    modified_wrist[-4:-2] = ref_state[-4:-2]
    both = modified_pose.copy()
    both[-4:-2] = modified_wrist[-4:-2]
    no_wrist = views.copy()
    no_wrist[:2] = 0
    no_wrist_state = state.copy()
    no_wrist_state[-4:-2] = 0.
    distance_only, kinematics_only, injected = state.copy(), state.copy(), ref_state.copy()
    distance_only[-2] = ref_state[-2]
    kinematics_only[2:20] = ref_state[2:20]
    injected[-2] = state[-2]
    return {"measured": (views, state), "reference_proprioception": (views, modified_pose),
            "reference_stow_distance_only": (views, distance_only), "reference_geometry_only": (views, kinematics_only),
            "reference_wrist": (mixed_view, modified_wrist), "reference_wrist_and_pose": (mixed_view, both),
            "no_wrist": (no_wrist, no_wrist_state), "reference_measured": (reference, ref_state),
            "inject_compact_stow_distance": (reference, injected)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("failed", "reference", "adapter", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = defaultdict(dict)
    original, reference = data(args.failed), data(args.reference)
    with connect_vla(args.adapter.resolve(), args.output / "smolvla.log", whole_task=True) as policy:
        if policy.metadata["view_schema"] != RESEARCH_SCHEMA:
            raise ValueError("Counterfactual channel mapping requires the relative-feedback schema")
        for name, (image, state) in inputs(*original, *reference).items():
            packed = dict(state=state.tolist(), views=base64.b64encode(image.tobytes()).decode("ascii"))
            for side, expected in (("left", Action.SELECT_LEFT), ("right", Action.SELECT_RIGHT)):
                out = policy.request(packed | dict(instruction=INSTRUCTIONS[side]))
                raw, margin = Action(out["action"]), out["margin"]
                result[name][side] = dict(action=raw.name, margin=margin, expected=expected.name,
                    success=raw == expected and margin >= policy.metadata["min_margin"],
                    referent_margin=out["scores"][expected]-out["scores"][Action.SELECT_LEFT if side == "right" else Action.SELECT_RIGHT],
                    scores=out["scores"])
        min_margin = policy.metadata["min_margin"]
    save(args.output / "result.json", dict(inputs={str(p.resolve()): file_hash(p) for p in (args.failed, args.reference, args.adapter)},
         min_margin=min_margin, variants=result, scope="Cross-record inference diagnostic. Swapped input is not a physically valid or deployed observation."))
    print(json.dumps({key: {side: row["action"] for side, row in values.items()} for key, values in result.items()}), flush=True)


if __name__ == "__main__":
    main()
