"""Repeat the V91 native regression with the original wheels and only the solver change."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

from . import orchard_preclose_contact_live as live
from . import orchard_wheel_friction_axis as wheel
from . import orchard_wheel_solver_check as solver
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


SCHEMA = "legacy-wheel-high-iterations-native-regression-v93"


def freeze(previous, mechanics, root):
    old = previous / "roster.json"
    roster, measured = map(read, (old, mechanics))
    slopes = [p for p in measured["pairs"] if p["frame"] == "legacy"]
    if (roster["schema"] != live.SCHEMA or measured["schema"] != solver.SCHEMA or len(slopes) != 2 or
            not all(p["high_iterations"]["passed"] for p in slopes)):
        raise ValueError("The solver-only condition must pass both original-wheel slope stops")
    inputs = roster["inputs"] | measured["inputs"] | fingerprints([old, mechanics, Path(__file__)])
    require_hashes(inputs)
    rows = [r for r in roster["cases"] if r["id"].endswith("_learned_contact")]
    if len(rows) != 2:
        raise ValueError("The exact two V91 contact-learner trials are required")
    root.mkdir(parents=True, exist_ok=False)
    for row in rows:
        source = previous / row["id"] / "protocol.json"
        cfg = read(source)
        if cfg["policy"] != "learned_contact" or cfg["case"] != row:
            raise ValueError("The original visual ranking assignment changed")
        target = root / row["id"] / "protocol.json"
        target.parent.mkdir()
        save(target, cfg | dict(solver_only=SCHEMA, inputs=cfg["inputs"] | inputs | fingerprints([source])))
        inputs |= fingerprints([target, source])
    save(root / "roster.json", dict(schema=live.SCHEMA, solver_only=SCHEMA, cases=rows, inputs=inputs,
         scope="Allow the tested convergence change without a friction-basis change. "
               "Keep both earlier V91 developmental assignments and do not use reserved conclusions."))


def worker(case):
    p = read(case / "protocol.json")
    if p.get("solver_only") != SCHEMA:
        raise ValueError("Only execute the signed solver-only conditions")
    original = wheel.brake.mount

    def mount(scene, plugin, torque, enabled):
        wheel.modify(scene, "legacy")
        path = scene / "world.sdf"
        tree = ET.parse(path)
        receipt = solver.apply_iterations(tree)
        tree.write(path, encoding="utf-8")
        save(scene / "solver_check.json", receipt)
        return original(scene, plugin, torque, enabled)

    with patch.object(wheel.brake, "mount", mount):
        live.worker(case)


def audit(root):
    roster = read(root / "roster.json")
    if roster.get("solver_only") != SCHEMA:
        raise ValueError("Not the solver-only native audit")
    live.audit(root)
    trace = root / "verified_live_contact.json"
    actual = read(trace)
    signed = actual["inputs"] | fingerprints([trace, Path(__file__)])
    for r in actual["rows"]:
        scene = Path(r["run"]) / "scene"
        frame = read(scene / "wheel_friction_frame.json")
        tree = ET.parse(scene / "world.sdf")
        if (frame["mode"] != "legacy" or frame["before"] != frame["after"] or
                frame["after"] != wheel.parameters(tree) or
                tree.findtext("world/physics/ode/solver/iters") != str(solver.ITERATIONS)):
            raise ValueError("The native replay changed the original wheel geometry")
        signed |= fingerprints([scene / "wheel_friction_frame.json", scene / "solver_check.json"])
    require_hashes(signed)
    save(root / "verified_native_regression.json", dict(schema=SCHEMA, rows=actual["rows"], inputs=signed))
    print(json.dumps(dict(trials=len(actual["rows"]), loaded=sum(r["full"] for r in actual["rows"]))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for key in ("root", "previous", "mechanics"):
        p.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=key == "root")
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.previous, a.mechanics, a.root)
    elif a.command == "record":
        with patch.object(wheel.runner, "__spec__", __spec__):
            wheel.runner.record(a.root, 2)
    elif a.command == "worker":
        worker(a.root)
    else:
        audit(a.root)
