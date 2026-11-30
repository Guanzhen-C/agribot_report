"""Select an unmodified sampled VLA chunk under the existing native constraints."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from ..continuous_chunk import EXECUTE_STEPS, MAX_GAP_M, MAX_STEP_M, MAX_STEP_RAD
from ..continuous_time_scaling import compile_timed_prefix
from ..parked_scene import FINGERS, JOINTS
from . import continuous_orchard_live as live, continuous_retimed_live as retimed
from .approach_capture import fingerprints


CANDIDATES = 8


def candidate_order(chunks, support):
    """Prefer agreement between the actual model samples, never a teacher target."""
    if not support:
        return []
    track = chunks[[i for i, _ in support], :EXECUTE_STEPS]
    values = np.concatenate((np.cumsum(track[..., :3], axis=1)/MAX_STEP_M,
                             .6*np.cumsum(track[..., 3:6], axis=1)/MAX_STEP_RAD,
                             .2*track[..., 6:]/MAX_GAP_M), axis=-1).reshape(len(support), -1)
    spread = np.median(np.linalg.norm(values[:, None]-values[None], axis=-1), axis=1)
    indices = sorted(range(len(support)), key=lambda i: (spread[i], -support[i][1], support[i][0]))
    return [support[i][0] for i in indices]


def select(chunks, compile):
    kinematic, checked, support = [], [], []
    for index, actions in enumerate(chunks):
        try:
            path = compile(actions, native_collision=False)
        except (RuntimeError, ValueError) as error:
            kinematic.append(dict(candidate=index, rejected=str(error)))
        else:
            support.append((index, len(path.segments)))
            kinematic.append(dict(candidate=index, timed_segments=len(path.segments)))
    for index in candidate_order(chunks, support):
        try:
            path = compile(chunks[index], native_collision=True)
        except (RuntimeError, ValueError) as error:
            checked.append(dict(candidate=index, rejected=str(error)))
        else:
            checked.append(dict(candidate=index, collision_checked_segments=len(path.segments)))
            return index, dict(kinematic=kinematic, collision=checked)
    return None, dict(kinematic=kinematic, collision=checked)


def run(args):
    dispatch, write = live.dispatch, live.save

    def sampled(arm, plant, predict, bounds, previous, record):
        from moveit_msgs.srv import GetStateValidity

        def choose(views, anchor, instruction):
            # The original dispatcher has already checked the parked simulator and paused its clock.
            now = arm.get_clock().now().nanoseconds
            q = np.array([arm.joints[n] for n in JOINTS+FINGERS])
            chunks = np.stack([predict(views, anchor, instruction) for _ in range(CANDIDATES)])

            def collision_free(row):
                request = GetStateValidity.Request(robot_state=arm.state(row), group_name="arm")
                return arm.call("/check_state_validity", GetStateValidity, request, timeout=3.).valid

            def compile(actions, native_collision):
                return compile_timed_prefix(anchor, actions, now, now, q, *bounds,
                    lambda p, rotation, seed: plant.solve(p, Rotation.from_quat(rotation), seed),
                    collision_free if native_collision else lambda _: True, plant.pose)

            index, details = select(chunks, compile)
            write(record.with_name(record.stem+"_candidates.json"), dict(selected=index,
                count=len(chunks), actions_before_dispatch=chunks.tolist(), **details))
            if index is None:
                raise RuntimeError("No unchanged VLA candidate passes the native timing and collision checks")
            # The original dispatcher still checks the actual timestamps, jaw limits and native path.
            return chunks[index]

        return dispatch(arm, plant, choose, bounds, previous, record)

    def protocol(path, doc):
        if path.name == "protocol.json":
            doc = doc | dict(inputs=doc["inputs"] | fingerprints([Path(__file__)]),
                candidate_count=CANDIDATES, candidate_selection="Measured joints and original native segment checks; "
                "rank agreed VLA samples; only a native emitted sample can be dispatched.")
        return write(path, doc)

    with patch.object(live, "dispatch", sampled), patch.object(live, "save", protocol):
        retimed.run(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "bench", "fit", "fixed-plugin", "output"):
        parser.add_argument("--"+name, type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--chunks", type=int, choices=range(1, 129), default=40, metavar="1..128")
    run(parser.parse_args())
