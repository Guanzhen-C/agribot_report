"""Test modest normal tire compliance with independently observed contact forces."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
from unittest.mock import patch
import xml.etree.ElementTree as ET

from . import orchard_solver_transfer as transfer
from . import orchard_wheel_friction_axis as wheel
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_station_reissue import replacement


SCHEMA = "normal-tire-compliance-witness-v96"
PARKS = ("t53004_007", "t63007_000")
MODES = ("rigid", "compliant")
SAG_M = .006
DAMPING_RATIO = .80
LOAD_NEWTONS = 5.
TIRES = ("front_left", "front_right", "rear_left", "rear_right")
PLUGIN_NAME = "research_traction_witness"


def parameters(doc):
    world = doc.find("world")
    physics = world.find("physics")
    if (physics.get("type") != "ode" or physics.find("ode") is not None or
            float(physics.findtext("max_step_size")) != .001):
        raise ValueError("Keep the baseline ODE physics settings")
    gravity = abs(float(world.findtext("gravity", "0 0 -9.8").split()[2]))
    car = world.find("model[@name='hil_ackermann']")
    mass = sum(float(x.text) for x in car.findall("link/inertial/mass"))
    if not 9.7 < gravity < 9.9 or not 50. <= mass <= 85.:
        raise ValueError("Unexpected vehicle weight or gravity")
    stiffness = (mass/4.) * gravity / SAG_M
    damping = 2. * DAMPING_RATIO * math.sqrt(stiffness * mass/4.)
    springs = [car.find(f"link[@name='{n}_wheel_link']/collision[@name='wheel_collision']/surface/contact/ode") for n in TIRES]
    return dict(mass_kg=mass, gravity_mps2=gravity, nominal_single_point_sag_m=SAG_M,
                nominal_damping_ratio=DAMPING_RATIO, kp=stiffness, kd=damping), springs


def change(doc, mode):
    if mode not in MODES:
        raise ValueError("Unregistered tire treatment")
    cfg, springs = parameters(doc)
    if any(float(s.findtext("kp")) != 1e9 or float(s.findtext("kd")) != 1. for s in springs):
        raise ValueError("Start from the original wheel contact surface")
    if mode == "compliant":
        for s in springs:
            for k in ("kp", "kd"):
                s.find(k).text = repr(cfg[k])
    return cfg


def freeze(previous, plugin, root):
    lock = previous / "roster.json"
    roster = read(lock)
    if roster["schema"] != transfer.SCHEMA or not plugin.is_file():
        raise ValueError("Use the signed development routes and the built read-only plugin")
    folder = Path(__file__).with_name("sim_traction_witness")
    signed = roster["inputs"] | fingerprints([lock, plugin, Path(__file__), folder/"CMakeLists.txt",
                                              folder/"traction_witness.cpp"])
    require_hashes(signed)
    root.mkdir(parents=True, exist_ok=False)
    cases, files = [], []
    for repeat in (1, 2):
        for idx, park in enumerate(PARKS):
            row, = [r for r in roster["cases"] if r["park_id"] == park and r["repeat"] == 1 and r["iterations"] == 50]
            original = previous / row["id"] / "protocol.json"
            cfg = read(original)
            for mode in MODES[::(-1 if (idx+repeat) % 2 == 0 else 1)]:
                a = row | dict(id=f"{park}_{repeat}_{mode}", repeat=repeat, treatment=mode)
                case = root / a["id"]
                case.mkdir()
                target = case / "protocol.json"
                save(target, cfg | dict(tire_contact_schema=SCHEMA, assignment=a, native_source=str(original),
                     traction_witness=str(plugin), inputs=signed | fingerprints([original])))
                cases.append(a)
                files.append(target)
    save(root / "roster.json", dict(schema=SCHEMA, inputs=signed | fingerprints(files), cases=cases,
         scope="One previously diagnosed and one terrain-extreme development site, two cold starts per condition. "
               "Only wheel contact kp/kd differ. Identical read-only instrumentation on both. "
               "No arm task, physical device, chassis constraint, or steering or pose modification."))
    print(json.dumps(dict(parks=PARKS, scheduled=len(cases))), flush=True)


def worker(case):
    from . import stem_view_trial

    p = read(case / "protocol.json")
    if p["tire_contact_schema"] != SCHEMA or p["assignment"]["iterations"] != 50:
        raise ValueError("Only the matched private contact study may use this launcher")
    original = wheel.modify

    def modify(scene, mode):
        original(scene, mode)
        target = scene / "world.sdf"
        doc = ET.parse(target)
        spec = change(doc, p["assignment"]["treatment"])
        plugin = ET.SubElement(doc.find("world"), "plugin", name=PLUGIN_NAME, filename=p["traction_witness"])
        ET.SubElement(plugin, "trace_file").text = str(scene.parent / "tire_contact_forces.jsonl")
        doc.write(target, encoding="utf-8")
        save(scene / "normal_tire_contact.json", spec)

    with (patch.object(wheel, "modify", modify), patch.object(wheel.station, "save", replacement(case, "trial")),
          patch.object(stem_view_trial, "light_private_world", lambda *_: None)):
        wheel.worker(case)


def loads(packet):
    vertical, normal = [0.]*4, [0.]*4
    deepest = 0.
    for pt in packet["contacts"]:
        idx, force, axis = pt["wheel"], pt["force_on_tire_world_n"], pt["normal"]
        depth = pt["depth_m"]
        if (not 0 <= idx < len(TIRES) or len(force) != 3 or len(axis) != 3 or
                not all(x is not None and math.isfinite(x) for x in [*force, *axis, depth]) or
                not .999 < math.dist(axis, (0., 0., 0.)) < 1.001 or axis[2] <= 0):
            raise ValueError("A contact packet lacks a finite wheel force and upward terrain normal")
        normal[idx] += sum(f*n for f, n in zip(force, axis, strict=True))
        vertical[idx] += force[2]
        deepest = max(deepest, depth)
    return normal, vertical, deepest


def summarize(packets, expected_weight):
    parsed = [loads(p) for p in packets]
    if not parsed or not any(p["contacts"] for p in packets):
        return None
    support_count = [sum(n > LOAD_NEWTONS for n in row[0]) for row in parsed]
    vertical = median(sum(row[1]) for row in parsed)
    if not .65 <= vertical / expected_weight <= 1.35:
        raise ValueError("Contact feedback did not account for a stationary vehicle's weight")
    return dict(samples=len(parsed), min_support=min(support_count), median_support=median(support_count),
                all_four_fraction=sum(n == 4 for n in support_count)/len(support_count),
                median_wheel_load_n={name: median(row[0][i] for row in parsed) for i, name in enumerate(TIRES)},
                median_vertical_n=vertical, vertical_to_weight=vertical/expected_weight,
                max_penetration_m=max(row[2] for row in parsed))


def verify_config(trial, row, p):
    scene = trial / "scene"
    cfg_path, world = scene / "normal_tire_contact.json", scene / "world.sdf"
    doc = ET.parse(world)
    law, springs = parameters(doc)
    desired = (law["kp"], law["kd"]) if row["treatment"] == "compliant" else (1e9, 1.)
    plug = doc.find(f"world/plugin[@name='{PLUGIN_NAME}']")
    if (read(cfg_path) != law or any(tuple(float(s.findtext(k)) for k in ("kp", "kd")) != desired for s in springs) or
            plug.get("filename") != p["traction_witness"] or plug.findtext("trace_file") != str(trial/"tire_contact_forces.jsonl")):
        raise ValueError("The observed world does not use the assigned tire treatment and witness")
    return law, fingerprints([cfg_path, world])


def audit(root, out):
    lock = root / "roster.json"
    p = read(lock)
    if p["schema"] != SCHEMA:
        raise ValueError("Use the locked normal-contact comparison")
    signed = p["inputs"] | fingerprints([lock, Path(__file__)])
    rows, pending = [], []
    for row in p["cases"]:
        case = root / row["id"]
        if not (case / "exit.json").is_file():
            pending.append(row)
            continue
        result, proof = wheel.measure(case, row)
        result.update(force=None, force_packets=0)
        trial = case / "trial"
        trace = trial / "tire_contact_forces.jsonl"
        if (trial / "mission.json").is_file():
            cfg, extra = verify_config(trial, row, read(case/"protocol.json"))
            packets = wheel.records(trace)
            if not packets or not all(0 < b["sim_ns"] - a["sim_ns"] <= 30_000_000 for a,b in zip(packets, packets[1:])):
                raise ValueError("Need a continuous native tire-force trace")
            result["force_packets"] = len(packets)
            e = result["evidence"]
            if e:
                brake = unique(read(trial/"mission.json")["events"], "registered_arc_brake", phase="mobile_to_pickup")
                stop = brake["source_stamp_sec"] + e["curve"][-1][0]
                tail = [r for r in packets if stop-1. <= r["sim_ns"]/1e9 <= stop]
                if len(tail) < 45:
                    raise ValueError("The final unrestrained rest lacks synchronized force packets")
                result["force"] = summarize(tail, cfg["mass_kg"]*cfg["gravity_mps2"])
            signed |= extra | fingerprints([trace])
        signed |= proof
        rows.append(result)
    require_hashes(signed)
    counts = {m: Counter("passed" if r["passed"] else "veto" for r in rows if r["treatment"] == m) for m in MODES}
    save(out, dict(schema=SCHEMA, inputs=signed, rows=rows, pending=pending, counts=counts,
         scope="Loads use world force on the tire projected onto upward terrain normals, not a motor cap. "
               "The pressure model uses a single-point nominal sag; sampled mesh contacts do not imply that actual sag."))
    print(json.dumps(dict(counts=counts, pending=len(pending), rows=[{k:r[k] for k in ("id","error","force_packets","force")}
                                                                 for r in rows])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for name in ("root", "previous", "plugin", "output"):
        p.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=name == "root")
    p.add_argument("--limit", type=int, default=4)
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.previous, a.plugin, a.root)
    elif a.command == "record":
        with patch.object(wheel.runner, "__spec__", __spec__):
            wheel.runner.record(a.root, a.limit)
    elif a.command == "worker":
        worker(a.root)
    else:
        audit(a.root, a.output)
