"""Check the verified wheel/solver candidate against the existing V91 whole mission."""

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


SCHEMA = "axle-high-iterations-native-regression-v93"


def freeze(previous, mechanics, root):
    old = previous / "roster.json"
    source = read(old)
    evidence = read(mechanics)
    verified = [p for p in evidence["pairs"] if p["frame"] == "axle"]
    if (source["schema"] != live.SCHEMA or evidence["schema"] != solver.SCHEMA or len(verified) != 2 or
            not all(p["high_iterations"]["passed"] for p in verified)):
        raise ValueError("The numerical candidate must independently pass both passive slope stops")
    signed = source["inputs"] | evidence["inputs"] | fingerprints([
        old, mechanics, Path(__file__), Path(wheel.__file__), Path(solver.__file__), solver.SDF_SCHEMA,
    ])
    require_hashes(signed)
    rows = [r for r in source["cases"] if r["id"].endswith("_learned_contact")]
    if len(rows) != 2:
        raise ValueError("Use the original two full contact-learner demonstrations")
    root.mkdir(parents=True, exist_ok=False)
    for r in rows:
        case = root / r["id"]
        case.mkdir()
        config = previous / r["id"] / "protocol.json"
        new = case / "protocol.json"
        old_results = previous / "verified_live_contact.json"
        native = read(config)
        save(new, native | dict(frame_revision=SCHEMA, inputs=native["inputs"] | signed |
                                fingerprints([config, old_results])))
        signed |= fingerprints([new, config, old_results])
    save(root / "roster.json", dict(schema=live.SCHEMA, frame_revision=SCHEMA, cases=rows, inputs=signed,
        scope="Development-only regression on V91's unchanged two visual ranking missions. "
              "The previously verified two passive stops nominate axle-aligned friction with higher iterations. "
              "No reserved outcomes or trained weights are changed."))


def worker(case):
    p = read(case / "protocol.json")
    if p.get("frame_revision") != SCHEMA:
        raise ValueError("Unexpected native development configuration")
    br = wheel.brake
    original = br.mount

    def mount(scene, plugin, torque, enabled):
        wheel.modify(scene, "axle")
        path = scene / "world.sdf"
        world = ET.parse(path)
        receipt = solver.apply_iterations(world)
        world.write(path, encoding="utf-8")
        save(scene / "solver_check.json", receipt)
        return original(scene, plugin, torque, enabled)

    with patch.object(br, "mount", mount):
        live.worker(case)


def audit(root):
    path = root / "roster.json"
    p = read(path)
    if p.get("frame_revision") != SCHEMA:
        raise ValueError("Not the exact mechanical regression")
    live.audit(root)
    trace = root / "verified_live_contact.json"
    report = read(trace)
    signed = report["inputs"] | fingerprints([trace, path, Path(__file__)])
    for r in report["rows"]:
        folder = Path(r["run"]) / "scene"
        world = folder / "world.sdf"
        cfg = ET.parse(world)
        initial = wheel.parameters(cfg)
        if (any(p["fdir1"] != "0 0 1" or p["mu"] != "1.5" or p["mu2"] != "1.8" for p in initial.values()) or
                cfg.findtext("world/physics/ode/solver/iters") != str(solver.ITERATIONS)):
            raise ValueError("Full task did not use the measured mechanical candidate")
        signed |= fingerprints([world, folder / "solver_check.json", folder / "wheel_friction_frame.json"])
    require_hashes(signed)
    save(root / "verified_native_regression.json", dict(schema=SCHEMA, inputs=signed, rows=report["rows"]))
    print(json.dumps(dict(loaded=sum(r["full"] for r in report["rows"]), trials=len(report["rows"]))), flush=True)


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
