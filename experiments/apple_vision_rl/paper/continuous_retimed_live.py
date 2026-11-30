"""Run the same local VLA checkpoint with exact-pose, rate-bounded execution."""

import argparse
from pathlib import Path
from unittest.mock import patch

from ..continuous_time_scaling import MAX_PREFIX_NS, RATE_FRACTION, compile_timed_prefix
from ..parked_scene import JOINTS
from . import continuous_bounded_jaw as bounded, continuous_orchard_live as live
from .approach_capture import fingerprints
from .continuous_receding_check import wait_for_still


def run(args):
    dispatch, write = live.dispatch, live.save

    def steady(arm, plant, predict, bounds, previous, record):
        completed = wait_for_still(arm)
        current_save, wait = live.save, arm.wait_joint_goal
        metadata = {}
        compiled = None

        def time_scale(*inputs):
            nonlocal compiled
            compiled = compile_timed_prefix(*inputs, fk=plant.pose)
            metadata.update(segments=compiled.segments, next_segment_refused=compiled.skipped,
                            duration_sim_sec=float(compiled.delays.sum()))
            return compiled.samples, compiled.delays

        def wait_measured(target, seconds):
            if compiled is None or tuple(target) != tuple(JOINTS):
                raise RuntimeError("Only the compiled predicted joint trajectory may be awaited")
            wait(target,.15+metadata["duration_sim_sec"])

        def signed_action(path, data):
            return current_save(path, data | dict(execution=metadata) if path == record else data)

        with (patch.object(live,"compile_prefix",time_scale),patch.object(live,"save",signed_action),
              patch.object(arm,"wait_joint_goal",wait_measured)):
            return dispatch(arm,plant,predict,bounds,max(previous,completed),record)

    def signed_protocol(path, doc):
        if path.name == "protocol.json":
            doc = doc | dict(inputs=doc["inputs"] | fingerprints([Path(__file__),
                Path(compile_timed_prefix.__code__.co_filename),Path(wait_for_still.__code__.co_filename)]),
                dispatch_policy="Highest certified prefix, same VLA endpoints, only temporal resampling and existing jaw bounds",
                max_prefix_sim_sec=MAX_PREFIX_NS/1.e9,max_stock_joint_rate_fraction=RATE_FRACTION)
        return write(path,doc)

    with patch.object(live,"dispatch",steady), patch.object(live,"save",signed_protocol):
        bounded.run(args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("reference","bench","fit","fixed-plugin","output"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--chunks",type=int,default=40,choices=range(1,129),metavar="1..128")
    run(p.parse_args())
