"""Freeze and compare ODE convergence on new drive-only development stations."""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

from . import orchard_confirmation_admission as admission
from . import orchard_confirmation_cohort as cohort
from . import orchard_contact_confirmation as holdout
from . import orchard_wheel_friction_axis as wheel
from . import orchard_wheel_solver_check as solver
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_station_reissue import replacement
from .terrain_replay import registered_mesh, support


SCHEMA = "paired-solver-development-transfer-v95"
LAYOUTS = (("central_leader", 711529, 53000, -.22), ("open_v", 851399, 63000, .19))
LOW, HIGH = 50, solver.ITERATIONS


def prepare(discovery, atlas, map_file, split, reserve, root):
    sealed = read(reserve)
    if sealed["schema"] != holdout.SCHEMA:
        raise ValueError("Use the existing evaluation lock as a disjointness check")
    frozen_trees = {r["tree"] for r in sealed["parks"].values()}
    candidate_trees = {group[2] + i for group in LAYOUTS for i in [*range(12), 99]}
    if frozen_trees & candidate_trees:
        raise ValueError("Development trees cannot overlap the original evaluation")
    root.mkdir(parents=True, exist_ok=False)
    with patch.object(cohort, "LAYOUTS", LAYOUTS):
        cohort.freeze(discovery / "design.json", map_file, split, root / "geometry")
    admission.prepare(root / "geometry/cohort.json", discovery, atlas, root / "proposals")
    save(root / "prepared.json", dict(schema=SCHEMA, reserve=str(reserve), inputs=fingerprints([
         Path(__file__), reserve, root / "geometry/cohort.json", root / "proposals/admission_proposals.json"])))


def select(candidates):
    """Use one position per tree, then spread the selected sites over predicted terrain demand."""
    first = {}
    for item in sorted(candidates, key=lambda q: (q["nomination_order"], q["park_id"])):
        first.setdefault(item["tree"], item)
    ordered = sorted(first.values(), key=lambda q: (q["terrain_demand_rad"], q["park_id"]))
    if len(ordered) < 3:
        raise ValueError("Each layout requires three different map-certified trees")
    return [ordered[i] for i in (0, (len(ordered)-1)//2, len(ordered)-1)]


def freeze(root, reference):
    source = root / "proposals/admission_proposals.json"
    reg, proposed, cfg = map(read, (root / "prepared.json", source, reference))
    if reg["schema"] != SCHEMA or cfg["schema"] != wheel.mobile.SCHEMA:
        raise ValueError("Require unexecuted development proposals and the validated native controller")
    native_file = Path(cfg["stationary"])
    native = read(native_file)
    signed = reg["inputs"] | proposed["inputs"] | cfg["inputs"] | native["inputs"] | fingerprints([
        reference, native_file, Path(cfg["wheel_plugin"]), Path(__file__), Path(wheel.__file__),
        Path(solver.__file__), solver.SDF_SCHEMA,
    ])
    require_hashes(signed)
    reserved = {r["tree"] for r in read(Path(reg["reserve"]))["parks"].values()}
    roster, checked, selected, data = [], [], [], {}
    for book in map(Path, proposed["nominations"]):
        defn = read(book)
        label = read(Path(defn["catalogue"]))["layout"]
        params, grid, stations, cat, hashes = holdout.load_layout(dict(checks={label: str(book.parent)}), label)
        scene = Path(read(cat)["source"])
        terrain_path, ground, wheels = registered_mesh(scene / "world.sdf", scene / "vehicle.sdf")
        keys = wheel.mobile.SUPPORT_KEYS
        signed |= hashes | fingerprints([terrain_path])
        indexes = {key: i for row in defn["rows"] for i, key in enumerate(row["selected"][holdout.FIXED_RULE])}
        available = []
        for tag, (tree, site, station) in stations.items():
            if tree in reserved:
                raise ValueError("A V92 confirmation tree was admitted to development")
            path, failures = holdout.route(station, params, grid)
            meta = dict(layout=label, tree=tree, site=site, park_id=tag, nomination_order=indexes[tag],
                        route_vetoes=failures, park=station["park"])
            if not failures:
                ingress = path["ingress"]["chosen"]["path"]
                values = [support(ground, wheels, *p) for p in [*ingress[::10], ingress[-1]]]
                peaks = {k: max(abs(v[k]) for v in values) for k in keys}
                meta.update(terrain_peaks_rad=peaks, terrain_demand_rad=max(peaks.values()))
                available.append(meta)
                data[(label, tag)] = params | dict(paths=path, park=station["park"]), cat
            checked.append(meta)
        selected.extend(select(available))
    if len(selected) != 6 or len({r["tree"] for r in selected}) != 6:
        raise ValueError("Exactly six distinct nominally eligible development trees are required")
    require_hashes(signed)
    runs = root / "blocked_assignments"
    runs.mkdir()
    for repeat in (1, 2):
        for i, park in enumerate(selected):
            label, tag = park["layout"], park["park_id"]
            params, cat = data[(label, tag)]
            for iterations in ((LOW, HIGH) if (repeat+i) % 2 else (HIGH, LOW)):
                ident = f"{label}_{tag}_{repeat}_{iterations}"
                case = runs / ident
                case.mkdir()
                a = dict(id=ident, layout=label, park_id=tag, tree=park["tree"], site=park["site"],
                         iterations=iterations, repeat=repeat, mode="legacy")
                local, protocol = case / "native.json", case / "protocol.json"
                job = native["job"] | dict(tree=a["tree"], site=a["site"], id=tag, park=params["park"], split="test")
                save(local, native | dict(inputs=signed, job=job, catalogue=str(cat), physical_profiles={"natural": {"twig": False}}))
                save(protocol, cfg | params | dict(inputs=signed | fingerprints([local]), stationary=str(local),
                     profiles=["natural"], frame_probe=wheel.SCHEMA, assignment=a, iteration_transfer=SCHEMA))
                roster.append(a)
    files = [runs / r["id"] / name for r in roster for name in ("native.json", "protocol.json")]
    save(runs / "roster.json", dict(schema=SCHEMA, inputs=signed | fingerprints(files), cases=roster,
         screened=checked, selected=selected, scope="Outcome-blind selection across terrain ranks on two new "
         "generated development layouts. Same wheels, 1 ms step, initial height rule and guards. Wheel model "
         "and drive unchanged. Drive only; no arm, ballast or chassis restraint."))
    print(json.dumps(dict(screened=len(checked), selected=selected, assignments=len(roster))), flush=True)


def worker(case):
    from . import stem_view_trial

    p = read(case / "protocol.json")
    if p["iteration_transfer"] != SCHEMA or p["assignment"]["iterations"] not in (LOW, HIGH):
        raise ValueError("Not a registered solver transfer assignment")
    original = wheel.modify

    def modify(scene, mode):
        original(scene, mode)
        target = scene / "world.sdf"
        doc = ET.parse(target)
        if p["assignment"]["iterations"] == HIGH:
            solver.apply_iterations(doc)
            doc.write(target, encoding="utf-8")

    with (patch.object(wheel, "modify", modify), patch.object(wheel.station, "save", replacement(case, "trial")),
          patch.object(stem_view_trial, "light_private_world", lambda *_: None)):
        wheel.worker(case)


def audit(root, out):
    roster_path = root / "roster.json"
    roster = read(roster_path)
    if roster["schema"] != SCHEMA or solver.default_iterations(solver.SDF_SCHEMA) != LOW:
        raise ValueError("Use the registered ODE convergence comparison")
    signed = roster["inputs"] | fingerprints([roster_path, Path(__file__)])
    pending, rows = [], []
    for row in roster["cases"]:
        case = root / row["id"]
        if not (case / "exit.json").is_file():
            pending.append(row)
            continue
        rec, hashes = wheel.measure(case, row)
        world = case / "trial/scene/world.sdf"
        if (case / "trial/mission.json").is_file():
            physics = ET.parse(world).find("world/physics")
            iters = physics.findtext("ode/solver/iters")
            if float(physics.findtext("max_step_size")) != .001 or (LOW if iters is None else int(iters)) != row["iterations"]:
                raise ValueError("Generated physics did not match the assigned convergence condition")
        rows.append(rec)
        signed |= hashes
    require_hashes(signed)
    counts = {str(n): Counter("passed" if r["passed"] else "veto" for r in rows if r["iterations"] == n) for n in (LOW, HIGH)}
    save(out, dict(schema=SCHEMA, inputs=signed, rows=rows, pending=pending, counts=counts))
    print(json.dumps(dict(counts=counts, pending=len(pending))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "freeze", "record", "worker", "audit"))
    for name in ("root", "discovery", "atlas", "map", "split", "reserve", "reference", "output"):
        p.add_argument("--" + name, type=lambda x: Path(x).resolve(), required=name == "root")
    p.add_argument("--limit", type=int, default=4)
    a = p.parse_args()
    if a.command == "prepare":
        prepare(a.discovery, a.atlas, a.map, a.split, a.reserve, a.root)
    elif a.command == "freeze":
        freeze(a.root, a.reference)
    elif a.command == "record":
        with patch.object(wheel.runner, "__spec__", __spec__):
            wheel.runner.record(a.root, a.limit)
    elif a.command == "worker":
        worker(a.root)
    else:
        audit(a.root, a.output)
