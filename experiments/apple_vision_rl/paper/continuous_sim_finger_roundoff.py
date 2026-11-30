"""Do not treat nanometre-scale Gazebo jaw-stop residue as commanded overtravel."""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ..continuous_chunk import MAX_GAP_M
from ..continuous_time_scaling import compile_timed_prefix
from . import continuous_feasible_ensemble as ensemble, continuous_retimed_live as retimed
from .approach_capture import fingerprints


ROUNDOFF_M = 1.e-8


def normalize_feedback(measured, lower, upper):
    value, low, high = (np.asarray(row, dtype=float) for row in (measured, lower, upper))
    if (any(row.shape != (8,) or not np.isfinite(row).all() for row in (value, low, high)) or
            np.any(value[:6] < low[:6]) or np.any(value[:6] > high[:6]) or
            not np.array_equal(low[6:], [0., 0.]) or not np.array_equal(high[6:], [MAX_GAP_M/2.]*2)):
        return measured, None
    legal = np.clip(value[6:], low[6:], high[6:])
    excursion = value[6:]-legal
    if not np.any(excursion) or np.max(np.abs(excursion)) > ROUNDOFF_M:
        return measured, None
    result = value.copy()
    result[6:] = legal
    return result, dict(raw_jaw_m=value[6:].tolist(), checked_initial_jaw_m=legal.tolist(),
                        signed_roundoff_m=excursion.tolist())


def run(args):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("97", "1") or os.environ.get("ROS_DISCOVERY_SERVER"):
        raise RuntimeError("This feedback representation is only valid in the private Gazebo trial")
    logged = set()
    save = ensemble.live.save

    def compile(anchor, actions, observation_ns, now_ns, measured, lower, upper, *rest, **kwargs):
        corrected, audit = normalize_feedback(measured, lower, upper)
        key = (now_ns, *map(float, measured[-2:]))
        if audit is not None and key not in logged:
            with (args.output/"sim_finger_roundoff.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(observation_ns=observation_ns, checked_ns=now_ns, **audit), allow_nan=False)+"\n")
            logged.add(key)
        return compile_timed_prefix(anchor, actions, observation_ns, now_ns, corrected, lower, upper, *rest, **kwargs)

    def signed(path, data):
        if path.name == "protocol.json":
            data |= dict(inputs=data["inputs"]|fingerprints([Path(__file__)]),
                jaw_feedback_roundoff_m=ROUNDOFF_M, policy_actions_unchanged=True, actuator_limits_unchanged=True)
        return save(path, data)

    with (patch.object(ensemble, "compile_timed_prefix", compile),patch.object(retimed, "compile_timed_prefix", compile),
          patch.object(ensemble.live,"save",signed)):
        ensemble.run(args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("reference","bench","fit","fixed-plugin","output"):
        p.add_argument("--"+arg,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--chunks",type=int,choices=range(1,129),default=112,metavar="1..128")
    run(p.parse_args())
