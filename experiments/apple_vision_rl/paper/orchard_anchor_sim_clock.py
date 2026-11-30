"""Retest native anchor stability using the fruit observer's ROS simulation clock."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import orchard_anchor_causal_stability as causal
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "sim-clock-rolling-native-anchor-stability-v105"
ARGS = ["--ros-args", "-p", "use_sim_time:=true"]


def research_observer(original):
    def managed(name, command, out, env=None):
        if name == "fruit_observer":
            if command[1:] != ["-m", "agribot_hil_apple.fruit_observer"]:
                raise ValueError("The research fruit observer command has changed")
            command = [*command, *ARGS]
        return original(name, command, out, env)
    return managed


def freeze(timing, stability, clocks, out):
    import full_local
    from agribot_hil_apple import fruit_observer

    clock_proof = clocks / "verified_clocks.json"
    previous = read(clock_proof)
    wrong_clock = [e for entries in previous["rows"].values() for e in entries
                   if not e["passed"] and e.get("body_ns", 0) >= 10**17 and
                   0 < e.get("rejected_max_ns", 0) < 10**14]
    if previous["pending"] or not wrong_clock:
        raise ValueError("Retain the previous raw observation of incompatible clock epochs")
    sources = previous["inputs"] | fingerprints([clock_proof, Path(__file__), Path(causal.__file__),
                                                 Path(fruit_observer.__file__), Path(full_local.__file__)])
    require_hashes(sources)
    with (patch.object(causal, "SCHEMA", SCHEMA),
          patch.object(causal, "fingerprints", lambda files: fingerprints(files) | sources)):
        causal.freeze(timing, stability, out)
    save(out / "observer_clock.json", dict(schema=SCHEMA, args=ARGS, previous=str(clock_proof), inputs=sources,
         scope="Only the research fruit observer uses Gazebo /clock rather than wall time. Its unstamped LinkStates "
               "are clocked at the observer callback, not treated as acquisition-time stamped by the sensor."))


def contract(root):
    path = root / "observer_clock.json"
    data = read(path)
    if data["schema"] != SCHEMA or data["args"] != ARGS:
        raise ValueError("Use the frozen research-only observer launch parameters")
    require_hashes(data["inputs"])
    return path, data


def worker(case):
    import full_local

    contract(case.parent)
    with (patch.object(causal, "SCHEMA", SCHEMA),
          patch.object(full_local, "managed", research_observer(full_local.managed))):
        causal.worker(case)


def audit(root):
    path, data = contract(root)
    with patch.object(causal, "SCHEMA", SCHEMA):
        causal.audit(root)
    result, clocks = root / "verified.json", root / "verified_clocks.json"
    accepted = read(clocks)
    for events in accepted["rows"].values():
        for e in events:
            if e.get("body_ns", 0) >= 10**14 or (e["passed"] and not 0 < e["body_ns"] <= e["depth_ns"]):
                raise ValueError("The body receipt is not on the native simulation clock")
    signed = accepted["inputs"] | data["inputs"] | fingerprints([path, result, clocks, Path(__file__)])
    require_hashes(signed)
    save(root / "verified_sim_clock.json", dict(schema=SCHEMA, inputs=signed, pending=accepted["pending"],
         rows=[dict(id=r["id"], mode=r["mode"], stage=r["stage"], anchors=len(r["proof"]), contact=r["contact"],
                    full=r["full"], error=r["error"], wait_ms=[e["wait_ns"] / 1e6 for e in r["proof"]])
               for r in read(result)["rows"]]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for k in ("root", "timing", "stability", "clocks"):
        p.add_argument("--" + k, required=k == "root", type=lambda s: Path(s).resolve())
    p.add_argument("--limit", type=int, default=4)
    a = p.parse_args()
    if a.command == "freeze":
        if any(x is None for x in (a.timing, a.stability, a.clocks)):
            p.error("Use the original archive comparison and both completed stability runs")
        freeze(a.timing, a.stability, a.clocks, a.root)
    elif a.command == "record":
        with patch.object(causal.stability.native.reference.tolerance.cross, "__spec__", __spec__):
            causal.stability.native.reference.tolerance.cross.record(a.root, a.limit)
    elif a.command == "worker":
        worker(a.root)
    else:
        audit(a.root)
