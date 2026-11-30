"""Compare ODE iterations at the same disjoint park, with passive tire witnesses."""

import argparse
import copy
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from unittest.mock import patch

from . import orchard_cross_stage_assay as assay
from . import orchard_disjoint_drive_qualification as prior
from . import orchard_measured_park_screen as measured
from . import orchard_solver_transfer as transfer
from . import orchard_tangent_contact as tangent
from . import orchard_tire_contact as tire
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save


SCHEMA = "witnessed-disjoint-solver-comparison-v116"
ORDER = ((1, transfer.LOW), (1, transfer.HIGH), (2, transfer.HIGH), (2, transfer.LOW))
WITNESS = "tire_contact_forces.jsonl"


def freeze(previous, plugin, out):
    roster, evidence = previous / "roster.json", previous / "verified_drive.json"
    locked, physical = map(read, (roster, evidence))
    if (locked.get("stage") != prior.SCHEMA or physical["pending"] or len(physical["rows"]) != 2 or
            any(r["passed"] or r["park_id"] != prior.TAG or not r.get("evidence") for r in physical["rows"]) or
            not plugin.is_file()):
        raise ValueError("Need both original physical stop failures and the built read-only witness")
    signed = locked["inputs"] | physical["inputs"] | fingerprints([roster, evidence, plugin, Path(__file__),
                Path(transfer.__file__), Path(tire.__file__), Path(tangent.__file__), Path(measured.__file__)])
    require_hashes(signed)
    out.mkdir(exist_ok=False, parents=True)
    cases, files = [], []
    for index, iterations in ORDER:
        base, = [r for r in locked["cases"] if r["repeat"] == index]
        parent = previous / base["id"] / "protocol.json"
        p = read(parent)
        row = base | dict(id=f"{prior.TAG}_{index}_ode{iterations}", iterations=iterations)
        d = out / row["id"] / "protocol.json"
        d.parent.mkdir()
        save(d, p | dict(stage=SCHEMA, assignment=row, witness=str(plugin), source=str(parent),
                        inputs=signed | p["inputs"] | fingerprints([parent])))
        cases.append(row)
        files.append(d)
    save(out / "roster.json", dict(schema=transfer.SCHEMA, stage=SCHEMA, source=locked["source"], cases=cases,
         inputs=signed | fingerprints(files), scope="Same 1 ms step, terrain, route, brake torques, starting pose, "
         "and physical gates. Each numerical setting uses identical passive instrumentation; never lock the chassis."))


def instrument(original, path):
    def change(scene, mode):
        original(scene, mode)
        target = scene / "world.sdf"
        doc = ET.parse(target)
        baseline = tire.change(doc, "rigid")
        plug = ET.SubElement(doc.find("world"), "plugin", name=tire.PLUGIN_NAME, filename=path)
        ET.SubElement(plug, "trace_file").text = str(scene.parent / WITNESS)
        doc.write(target, encoding="utf-8")
        save(scene / "rigid_wheel_witness.json", baseline)
    return change


def worker(case):
    p = read(case / "protocol.json")
    r = p["assignment"]
    if p.get("stage") != SCHEMA or (r["repeat"], r["iterations"]) not in ORDER or r["park_id"] != prior.TAG:
        raise ValueError("Only the original private repeated arrivals may run here")
    require_hashes(p["inputs"])
    with patch.object(transfer.wheel, "modify", instrument(transfer.wheel.modify, p["witness"])):
        transfer.worker(case)


def forces(case, row):
    p = read(case / "protocol.json")
    out = case / "trial"
    mission = out / "mission.json"
    if not mission.is_file():
        return None, {}
    world, params, trace = (out / name for name in ("scene/world.sdf", "scene/rigid_wheel_witness.json", WITNESS))
    raw = ET.parse(world)
    plug = raw.find(f"world/plugin[@name='{tire.PLUGIN_NAME}']")
    if (plug.get("filename") != p["witness"] or plug.findtext("trace_file") != str(trace)):
        raise ValueError("Both physical conditions must have the same independent tire source")
    reference = copy.deepcopy(raw)
    physics = reference.find("world/physics")
    ode = physics.find("ode")
    if ode is not None:
        if row["iterations"] != transfer.HIGH or [x.tag for x in ode] != ["solver"]:
            raise ValueError("Only the solver iteration count may change")
        physics.remove(ode)
    law, springs = tire.parameters(reference)
    if law != read(params) or any((float(s.findtext("kp")), float(s.findtext("kd"))) != (1e9, 1.) for s in springs):
        raise ValueError("The candidate did not keep the original rigid tire contacts")
    signed = fingerprints([world, params, trace, mission])
    stopped = unique(read(mission)["events"], "registered_arc_brake", phase="mobile_to_pickup")
    packets = transfer.wheel.records(trace)
    if not stopped:
        return dict(available=False, reason="No measured brake trigger", packets=len(packets)), signed
    end = stopped["source_stamp_sec"] + transfer.wheel.MONITOR_S
    sampled = [r for r in packets if end - 1. <= r["sim_ns"] / 1e9 <= end]
    try:
        result = tire.summarize(sampled, law["mass_kg"] * law["gravity_mps2"]) if len(sampled) >= 45 else None
    except ValueError as e:
        return dict(available=False, reason=str(e), packets=len(packets)), signed
    if result is None:
        return dict(available=False, reason="No physical force coverage during the last second", packets=len(packets)), signed
    return result | dict(available=True, packets=len(packets), inward_force_samples=sum(
         f < -1. for q in sampled for f in tangent.normal_projection(q["contacts"]))), signed


def audit(root):
    file = root / "verified_drive.json"
    transfer.audit(root, file)
    p, result = map(read, (root / "roster.json", file))
    if (p.get("stage") != SCHEMA or result["pending"] or
            [(r["repeat"], r["iterations"]) for r in result["rows"]] != list(ORDER)):
        raise ValueError("Use the complete actual comparison")
    signed = result["inputs"] | fingerprints([file, Path(__file__)])
    rows = []
    for r in result["rows"]:
        source, hashes = forces(root / r["id"], r)
        signed |= hashes
        rows.append(r | dict(tire_force=source, force_supported=bool(source and source["available"] and
                                                                    source["max_penetration_m"] <= tangent.MAX_DEPTH_M)))
    admission = [r for r in rows if r["iterations"] == transfer.HIGH and r["passed"] and r["force_supported"]]
    require_hashes(signed)
    evidence = root / "verified_witnessed.json"
    save(evidence, dict(schema=SCHEMA, inputs=signed, rows=rows,
         high_candidate_for_sensor_checks=len(admission) == 2,
         scope="A numerical effect at this route is not a proven real-vehicle mechanism. Neither a successful "
               "worker exit nor an instrumented but failed stop authorizes manipulation."))
    print(json.dumps({str(k): [r["passed"] for r in rows if r["iterations"] == k]
                     for k in (transfer.LOW, transfer.HIGH)}), flush=True)
    if len(admission) == 2:
        src = Path(p["source"])
        nom = read(src)
        original, = [r for r in nom["rows"] if prior.TAG in r["parks"]]
        poses = []
        for r in admission:
            pose, hashes = measured.base_at_end(root / r["id"] / "trial", r)
            poses.append(pose)
            signed |= hashes
        out = root / "measured"
        out.mkdir()
        park = original["parks"][prior.TAG] | dict(base=poses[0], bases=poses)
        save(out / "nominations.json", nom | dict(study=SCHEMA, rows=[original | dict(parks={prior.TAG: park})],
             inputs=signed | fingerprints([src, evidence]), scope="Camera/MoveIt only at both measured high-iteration stops"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit", "capture", "arm", "report"))
    for k in ("root", "previous", "plugin"):
        p.add_argument("--" + k, required=k == "root", type=lambda s: Path(s).resolve())
    a = p.parse_args()
    wheel = transfer.wheel
    if a.command == "freeze":
        freeze(a.previous, a.plugin, a.root)
    elif a.command == "worker":
        worker(a.root)
    elif a.command == "record":
        with patch.object(wheel.runner, "__spec__", __spec__):
            wheel.runner.record(a.root, len(ORDER))
    elif a.command == "audit":
        audit(a.root)
    elif read(a.root / "nominations.json").get("study") == SCHEMA:
        {"capture": assay.capture, "arm": assay.arm, "report": assay.report}[a.command](a.root)
    else:
        raise ValueError("Only observe independently reproduced actual arrivals")
