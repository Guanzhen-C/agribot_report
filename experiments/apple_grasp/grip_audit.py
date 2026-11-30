"""Check that a fruit was carried with a fixed and physically steady grasp."""

import json

import numpy as np


MAX_REVERSAL_M = .00015
MAX_STEP_M = .00050


def audit(path, result):
    grip, hold, release = (result["grip"]["sim_s"], result["grip_hold"],
                           result["release_command_sim_s"])
    settled = hold["established_sim_s"]
    if not grip < settled < result["detach"]["sim_s"] < release:
        raise ValueError("No timed jaw hold before physical detachment")
    if result["detachment_attempts"] != [{"mode": "axial"}]:
        raise ValueError("The gripper did not use one steady axial pull")

    streams = {"measured": {}, "command": {}}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            stamp = row["t_ns"] / 1e9
            start = grip if row["kind"] == "measured" else settled
            if start <= stamp < release:
                streams[row["kind"]][stamp] = row["jaws_m"]

    def samples(kind, start):
        rows = sorted(streams[kind].items())
        if len(rows) < 3:
            raise ValueError(f"No complete {kind} jaw trace")
        times = np.asarray([t for t, _ in rows])
        gap = max(np.diff(times).max(), times[0] - start, release - times[-1])
        values = np.asarray([v for _, v in rows])
        if gap > .20 or values.shape != (len(rows), 2) or not np.isfinite(values).all():
            raise ValueError(f"Missing or invalid {kind} jaw feedback during the grasp")
        return values

    measured = samples("measured", grip)
    commands = samples("command", settled)
    target = np.asarray(hold["jaws_m"])
    if target.shape != (2,) or not np.allclose(commands, target, atol=1.e-7, rtol=0.):
        raise ValueError("The finger command changed after the grip hold was established")

    # The middle sample must stay close to the interval spanned by its neighbors.
    # This separates jitter from a single elastic shift when the stem detaches.
    low = np.minimum(measured[:-2], measured[2:])
    high = np.maximum(measured[:-2], measured[2:])
    reversals = np.maximum(low - measured[1:-1], measured[1:-1] - high)
    reversal = float(max(0., reversals.max()))
    step = float(np.abs(np.diff(measured, axis=0)).max())
    if reversal > MAX_REVERSAL_M or step > MAX_STEP_M:
        raise ValueError(f"Measured finger motion exceeded the stability limits: "
                         f"{reversal * 1000:.3f} mm reversal, {step * 1000:.3f} mm step")
    return dict(measured_samples=len(measured), command_samples=len(commands),
                max_reversal_m=reversal, max_step_m=step,
                limit_reversal_m=MAX_REVERSAL_M, limit_step_m=MAX_STEP_M)
