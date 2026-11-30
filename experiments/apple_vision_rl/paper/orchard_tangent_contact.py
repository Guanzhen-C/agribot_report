"""Compare the original rotating friction direction with ODE's terrain tangent basis."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

from scipy.spatial.transform import Rotation

from . import orchard_solver_transfer as transfer
from . import orchard_tire_contact as tire
from . import orchard_wheel_friction_axis as wheel
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save


SCHEMA = "ground-tangent-direction-development-v97"
PARKS = ("t53004_007", "t53002_001")
MODES = ("rotating", "terrain_tangent")
MAX_DEPTH_M = .008


def change(doc, treatment):
    nominal = tire.change(doc, "rigid")
    if treatment not in MODES:
        raise ValueError("Use a sealed friction-direction assignment")
    original = wheel.parameters(doc)
    if any((row["mu"], row["mu2"], row["fdir1"]) != ("1.8", "1.5", "1 0 0") for row in original.values()):
        raise ValueError("Keep the original two friction coefficients")
    if treatment == "terrain_tangent":
        model = doc.find("world/model[@name='hil_ackermann']")
        for link in tire.TIRES:
            node = model.find(f"link[@name='{link}_wheel_link']/collision[@name='wheel_collision']/surface/friction/ode/fdir1")
            node.text = "0 0 0"
    return nominal


def freeze(previous, witness, root):
    lock, observed = previous / "roster.json", witness / "verified_first_pair.json"
    p, r = read(lock), read(observed)
    if p["schema"] != transfer.SCHEMA or r["schema"] != tire.SCHEMA:
        raise ValueError("Use the frozen native routes and read-only force receipts")
    rigid, = [q for q in r["rows"] if q["treatment"] == "rigid"]
    source = read(witness / rigid["id"] / "protocol.json")
    bin_path = Path(source["traction_witness"])
    signed = p["inputs"] | r["inputs"] | fingerprints([lock, observed, bin_path, Path(__file__)])
    require_hashes(signed)
    root.mkdir(parents=True, exist_ok=False)
    cases, files = [], []
    for rep in (1, 2):
        for i, park in enumerate(PARKS):
            old, = [q for q in p["cases"] if q["park_id"] == park and q["iterations"] == 50 and q["repeat"] == 1]
            protocol = previous / old["id"] / "protocol.json"
            cfg = read(protocol)
            for method in MODES[::(-1 if (i+rep) % 2 == 0 else 1)]:
                row = old | dict(id=f"{park}_{rep}_{method}", repeat=rep, treatment="rigid", friction_basis=method)
                case = root / row["id"]
                case.mkdir()
                target = case / "protocol.json"
                save(target, cfg | dict(tire_contact_schema=tire.SCHEMA, tangent_schema=SCHEMA, assignment=row,
                     traction_witness=str(bin_path), source=str(protocol), inputs=signed | fingerprints([protocol])))
                files.append(target)
                cases.append(row)
    save(root / "roster.json", dict(schema=SCHEMA, cases=cases, inputs=signed | fingerprints(files),
         scope="One weak-stop and one steep restricted-arc developmental park. Each exact native route and "
               "start pose are repeated in counterbalanced order, same wheels and stiffness. Only fdir1 changes. "
               "Require unchanged rest/pose gates and at most 8 mm measured penetration for a valid stop."))


def worker(case):
    p = read(case / "protocol.json")
    if p["tangent_schema"] != SCHEMA or p["assignment"]["treatment"] != "rigid":
        raise ValueError("No soft-contact or unregistered treatment")
    original_change = tire.change

    def setup(doc, mode):
        if mode != "rigid":
            raise ValueError("The tangent comparison never changes springs")
        with patch.object(tire, "change", original_change):
            return change(doc, p["assignment"]["friction_basis"])

    with patch.object(tire, "change", setup):
        tire.worker(case)


def normal_projection(contacts):
    return [sum(f*n for f,n in zip(c["force_on_tire_world_n"], c["normal"], strict=True))
            for c in contacts]


def observe(case, row):
    protocol, exit_file = case / "protocol.json", case / "exit.json"
    p, x = read(protocol), read(exit_file)
    if p["assignment"] != row or x["job"] != row:
        raise ValueError("The original paired plan changed")
    law_files = x["inputs"] | fingerprints([protocol, exit_file, case/"run.log"])
    trial = case/"trial"
    record = row | dict(passed=False, reached_arrival=False, ingress=None, rest=None, force=None, poses=None)
    if not (trial/"mission.json").is_file():
        return record | dict(error=(case/"run.log").read_text().splitlines()[-1]), law_files
    data, arm = read(trial/"mission.json"), read(trial/"harvest.json")["events"]
    frames = read(trial/"scene/wheel_friction_frame.json")
    raw = ET.parse(trial/"scene/world.sdf")
    values = wheel.parameters(raw)
    expected = frames["after"] if row["friction_basis"] == "rotating" else {
        k: v | dict(fdir1="0 0 0") for k,v in frames["after"].items()}
    if (values != expected or data["physical_can"] or data["harvested"] or any(
            e["event"] in ("simulation_parking_constraint", "fixed_parking_pose_witness", "task_action_executed") for e in arm)):
        raise ValueError("Only the prescribed friction orientation may change; no stabilization by restraint")
    nominal, more = tire.verify_config(trial, row, p)
    sensors = trial/"tire_contact_forces.jsonl"
    packets = wheel.records(sensors)
    if not packets:
        raise ValueError("No direct contact feedback received")
    loads = [v for q in packets for v in normal_projection(q["contacts"])]
    depths = [z["depth_m"] for q in packets for z in q["contacts"]]
    record.update(force=dict(packets=len(packets), projections=len(loads), projection_min_n=min(loads, default=None),
        below_negative_1n=sum(f < -1. for f in loads), max_depth_m=max(depths, default=None), stopped=None),
        error=data.get("error"))
    law_files |= more | fingerprints([sensors])
    events = data["events"]
    stop = unique(events, "registered_arc_brake", phase="mobile_to_pickup")
    record["reached_arrival"] = x["code"] == 0
    if not stop:
        return record, law_files
    trace = trial/"nav_truth.jsonl"
    t0 = stop["source_stamp_sec"]
    samples = wheel.passive_window(wheel.records(trace), t0, t0+wheel.MONITOR_S)
    record["ingress"] = wheel.command_receipts(trace, events)["mobile_to_pickup"]
    if not samples or samples[-1]["sim_time_sec"] < t0+wheel.MONITOR_S-.18:
        return record, law_files
    first = next(a for a in reversed(samples) if samples[-1]["sim_time_sec"]-a["sim_time_sec"] >= wheel.station.WINDOW_S)
    end = samples[-1]
    rest = wheel.station.settled(samples, dict(first_s=first["sim_time_sec"], last_s=end["sim_time_sec"],
                   start_pose=first["pose"], end_pose=end["pose"]))
    park = data["manifest"]["mobile_research"]["park"]
    rpy = Rotation.from_quat(end["pose"][3:]).as_euler("xyz")
    delta = math.remainder(float(rpy[2])-park[2], math.tau)
    xy = math.dist(end["pose"][:2], park[:2])
    chassis = wheel.chassis(trial/"base_contacts.jsonl", data["manifest"]["mobile_research"]["contact_topics"])
    final = [q for q in packets if end["sim_time_sec"]-1. <= q["sim_ns"]/1e9 <= end["sim_time_sec"]]
    if len(final) < 45:
        raise ValueError("Missing force coverage during the measured rest interval")
    try:
        forces = tire.summarize(final, nominal["mass_kg"]*nominal["gravity_mps2"])
    except ValueError as error:
        record["force"]["coverage_error"] = str(error)
        forces = None
    record.update(rest=rest, poses=dict(xy_error_m=xy, yaw_error_rad=delta, roll_pitch_rad=list(rpy[:2])),
        passed=bool(record["reached_arrival"] and rest and rest["passed"] and xy <= .06 and abs(delta)<=.10 and
                    max(map(abs,rpy[:2]))<=.15 and chassis["instrumented"] and not chassis["unexpected"] and
                    forces and depths and max(depths)<=MAX_DEPTH_M))
    record["force"]["stopped"] = forces
    return record, law_files


def audit(root, output):
    lock = root/"roster.json"
    p = read(lock)
    if p["schema"] != SCHEMA:
        raise ValueError("Use a matched whole-route direction experiment")
    signed = p["inputs"] | fingerprints([lock, Path(__file__)])
    rows, pending = [], []
    for row in p["cases"]:
        case = root/row["id"]
        if not (case/"exit.json").is_file():
            pending.append(row)
            continue
        result, hashes = observe(case, row)
        signed |= hashes
        rows.append(result)
    require_hashes(signed)
    counts = {mode: Counter("passed" if r["passed"] else "veto" for r in rows if r["friction_basis"] == mode) for mode in MODES}
    save(output, dict(schema=SCHEMA, inputs=signed, rows=rows, pending=pending, counts=counts,
                      scope="Only development, with unchanged drive and rest tolerances. Force projections are "
                            "samples, not independent trial counts or proof of a real-tire fault."))
    print(json.dumps(dict(counts=counts, pending=len(pending))), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for k in ("root", "previous", "witness", "output"):
        p.add_argument("--"+k, type=lambda q: Path(q).resolve(), required=k=="root")
    p.add_argument("--limit", type=int, default=4)
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.previous, a.witness, a.root)
    elif a.command == "record":
        with patch.object(wheel.runner, "__spec__", __spec__):
            wheel.runner.record(a.root, a.limit)
    elif a.command == "worker":
        worker(a.root)
    else:
        audit(a.root, a.output)
