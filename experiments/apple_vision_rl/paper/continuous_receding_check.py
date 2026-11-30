"""Execute the longest certified prefix, and always re-observe before replanning."""

import argparse
from functools import partial
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from .. import continuous_execution as compiler
from ..continuous_chunk import EXECUTE_STEPS, MAX_JOINT_AGE_NS
from . import continuous_bounded_jaw as bounded, continuous_orchard_live as live
from .approach_capture import fingerprints


STILL_NS = 120_000_000


def still_feedback(history, now):
    causal = [row for row in history if row[0] <= now]
    if not causal:
        return None
    end = causal[-1][0]
    frames = [row for row in causal if end-STILL_NS-70_000_000 <= row[0] <= end]
    if (not 0 <= now-end <= MAX_JOINT_AGE_NS or len(frames) < 3 or end-frames[0][0] < STILL_NS
            or any(b[0]-a[0] > 70_000_000 or b[0] <= a[0] for a,b in zip(frames,frames[1:]))):
        return None
    spread = np.ptp([q for _,q in frames], axis=0)
    return end if np.all(spread[:6] <= .004) and np.all(spread[6:] <= .00020) else None


def wait_for_still(arm):
    import rclpy

    limit = time.monotonic()+6.
    while time.monotonic() < limit:
        rclpy.spin_once(arm, timeout_sec=.02)
        stamp = still_feedback(arm.measured, arm.get_clock().now().nanoseconds)
        if stamp is not None:
            return stamp
    raise TimeoutError("Joint feedback did not stabilize; no new continuous action may execute")


def longest_prefix(attempt):
    denied = []
    for count in range(EXECUTE_STEPS, 0, -1):
        try:
            return attempt(count)
        except (ValueError, RuntimeError) as error:
            denied.append(f"{count}: {error}")
    raise RuntimeError("No safe prefix of this predicted chunk: " + "; ".join(denied))


def run(args):
    dispatch, save = live.dispatch, live.save

    def select(*inputs):
        def compile_n(count):
            with patch.object(compiler, "prefix_targets", partial(prefix_targets,count=count)):
                return compiler.compile_prefix(*inputs)

        prefix_targets = compiler.prefix_targets
        return longest_prefix(compile_n)

    def steady(arm, plant, predict, bounds, previous, record):
        stamp = wait_for_still(arm)
        return dispatch(arm, plant, predict, bounds, max(stamp,previous), record)

    def signed(path, value):
        if path.name == "protocol.json":
            value = value | dict(inputs=value["inputs"] | fingerprints([Path(__file__), Path(compiler.__file__)]),
                                 dispatch_policy="longest collision- and rate-checked 1..4 step prefix with fresh joint stillness")
        return save(path, value)

    with (patch.object(live, "compile_prefix", select), patch.object(live, "dispatch", steady),
          patch.object(live, "save", signed)):
        bounded.run(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("reference", "bench", "fit", "fixed-plugin", "output"):
        parser.add_argument("--"+key, type=lambda v:Path(v).resolve(), required=True)
    parser.add_argument("--chunks", type=int, default=128, metavar="1..300")
    a = parser.parse_args()
    if not 1 <= a.chunks <= 300:
        parser.error("--chunks must be between 1 and 300")
    run(a)
