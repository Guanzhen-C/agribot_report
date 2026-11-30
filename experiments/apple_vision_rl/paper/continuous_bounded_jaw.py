"""Replay the same continuous head with only its modeled jaw travel bounded."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..continuous_chunk import MAX_GAP_M
from ..continuous_policy_wire import window
from . import continuous_orchard_live as live
from .approach_capture import fingerprints


def bound_jaw(actions):
    bounded = window({"actions":actions}).copy()
    bounded[:, 6] = np.clip(bounded[:, 6], 0., MAX_GAP_M)
    return bounded


def run(args):
    original_connect, write = live.connect, live.save

    @contextmanager
    def connect(checkpoint, log, expected_hash):
        with original_connect(checkpoint, log, expected_hash) as policy:
            step = 0

            def preview(views, current, instruction):
                nonlocal step
                a = policy(views, current, instruction)
                candidate = bound_jaw(a)
                write(log.parent/f"raw_prediction_{step:04d}.json", dict(
                    raw_actions=a.tolist(), proposed_after_jaw_limit=candidate.tolist(),
                    jaw_projections=int(np.count_nonzero(candidate[:,6] != a[:,6]))))
                step += 1
                return candidate

            yield preview

    def save(path, doc):
        if path.name == "protocol.json":
            doc = doc | dict(jaw_command_envelope_m=[0., MAX_GAP_M],
                             inputs=doc["inputs"] | fingerprints([Path(__file__)]))
        return write(path, doc)

    with patch.object(live, "connect", connect), patch.object(live, "save", save):
        live.run(args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("reference", "bench", "fit", "fixed-plugin", "output"):
        p.add_argument("--"+field, type=lambda v: Path(v).resolve(), required=True)
    p.add_argument("--chunks", type=int, default=128, metavar="1..300")
    arguments = p.parse_args()
    if not 1 <= arguments.chunks <= 300:
        p.error("--chunks must be between 1 and 300")
    run(arguments)
