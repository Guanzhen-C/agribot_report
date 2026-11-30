"""Cross the original wheel-frame diagnosis with a higher ODE iteration count."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

from . import orchard_wheel_friction_axis as study
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_station_reissue import replacement


SCHEMA = "wheel-friction-frame-convergence-check-v93"
SDF_SCHEMA = Path("/usr/share/sdformat9/1.7/physics.sdf")
ITERATIONS = 150


def default_iterations(schema):
    solver = ET.parse(schema).find("./element[@name='ode']/element[@name='solver']")
    return int(solver.find("element[@name='iters']").get("default"))


def apply_iterations(doc):
    physics = doc.find("world/physics")
    if (physics is None or physics.get("type") != "ode" or physics.find("ode") is not None or
            float(physics.findtext("max_step_size")) != .001):
        raise ValueError("Keep the original time step and require the untouched default ODE solver")
    origin = default_iterations(SDF_SCHEMA)
    if origin != 50:
        raise ValueError("The installed default is not the registered baseline")
    ET.SubElement(ET.SubElement(ET.SubElement(physics, "ode"), "solver"), "iters").text = str(ITERATIONS)
    return dict(before=origin, after=ITERATIONS, step_seconds=.001)


def freeze(original, root):
    source = original / "roster.json"
    roster = read(source)
    if roster["schema"] != study.SCHEMA or not roster.get("reissue"):
        raise ValueError("Use the immutable baseline with its startup write fix")
    signed = roster["inputs"] | fingerprints([source, Path(__file__), SDF_SCHEMA])
    require_hashes(signed)
    rows = [r for r in roster["cases"] if r["park_id"] == "rolling_slope"]
    if len(rows) != 4:
        raise ValueError("Both tire frames and both cold starts are required")
    root.mkdir(parents=True, exist_ok=False)
    for row in rows:
        prior = original / row["id"] / "protocol.json"
        cfg = read(prior)
        expected = cfg["inputs"] | fingerprints([prior, Path(__file__), SDF_SCHEMA])
        target = root / row["id"] / "protocol.json"
        target.parent.mkdir()
        save(target, cfg | dict(iteration_probe=SCHEMA, inputs=expected, original=str(prior)))
        signed |= fingerprints([target])
    save(root / "roster.json", dict(schema=SCHEMA, inputs=signed, cases=rows, baseline=str(original),
        scope="Repeat each slope assignment at 150 instead of 50 ODE solver iterations. "
              "Keep wheel coefficients, limits, time step, route and controller unchanged. "
              "Numerical sensitivity only; not evidence of a cause established on real terrain."))


def worker(case):
    p = read(case / "protocol.json")
    if p["iteration_probe"] != SCHEMA:
        raise ValueError("Not a numerical development probe")
    require_hashes(p["inputs"])
    original = study.modify

    def modify(scene, mode):
        original(scene, mode)
        target = scene / "world.sdf"
        tree = ET.parse(target)
        proof = apply_iterations(tree)
        tree.write(target, encoding="utf-8")
        save(scene / "solver_check.json", proof)

    with (patch.object(study, "modify", modify),
          patch.object(study.station, "save", replacement(case, "trial"))):
        study.worker(case)


def audit(root):
    path = root / "roster.json"
    roster = read(path)
    if roster["schema"] != SCHEMA:
        raise ValueError("Unexpected solver roster")
    baseline = Path(roster["baseline"])
    old_path = baseline / "verified_brake_frame.json"
    old = read(old_path)
    if old["schema"] != study.SCHEMA:
        raise ValueError("Audit the baseline before comparing numerical settings")
    signed = roster["inputs"] | old["inputs"] | fingerprints([path, old_path, Path(__file__)])
    pairs = []
    for row in roster["cases"]:
        case = root / row["id"]
        result, more = study.measure(case, row)
        scene = case / "trial/scene"
        physics = ET.parse(scene / "world.sdf").find("world/physics")
        before = ET.parse(baseline / row["id"] / "trial/scene/world.sdf").find("world/physics")
        after = physics.find("ode")
        reported = read(scene / "solver_check.json")
        if (reported != dict(before=50, after=ITERATIONS, step_seconds=.001) or
                int(after.findtext("solver/iters")) != ITERATIONS):
            raise ValueError("Simulation input did not use the modified iteration setting")
        physics.remove(after)
        if ET.tostring(physics) != ET.tostring(before):
            raise ValueError("Another physics setting changed")
        earlier, = (r for r in old["rows"] if r["id"] == row["id"])
        signed |= more | fingerprints([scene / "solver_check.json", scene / "world.sdf"])
        pairs.append(dict(frame=row["mode"], repeat=row["repeat"], original=earlier, high_iterations=result))
    require_hashes(signed)
    save(root / "verified_solver.json", dict(schema=SCHEMA, inputs=signed, pairs=pairs))
    print(json.dumps([[{k:r[k] for k in ("id","passed","error")} for r in
                       (p["original"], p["high_iterations"])] for p in pairs]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    p.add_argument("--original", type=lambda s: Path(s).resolve())
    p.add_argument("--root", required=True, type=lambda s: Path(s).resolve())
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.original, a.root)
    elif a.command == "record":
        with patch.object(study.runner, "__spec__", __spec__):
            study.runner.record(a.root, 4)
    elif a.command == "worker":
        worker(a.root)
    else:
        audit(a.root)
