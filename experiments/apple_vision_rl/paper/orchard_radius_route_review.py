"""Audit the observed ingress vetoes and screen a safer route to the same park."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from . import orchard_radius_confirmation_arrivals as arrivals
from .approach_capture import fingerprints, require_hashes
from .joint_routes import CURVATURE_FRACTION, CURVATURE_STEPS, arc
from .joint_stations import footprint_rectangle, read, save
from .mobile_map import blocked_segment
from .route_arc_control import ForwardArc
from .terrain_replay import registered_mesh, support


SCHEMA = "same-park-route-convergence-review-v128"
LENGTHS_M = (1.25, 1.45, 1.65, 1.85)


def dynamics(r, raw, fit, ground, wheels):
    evidence = []
    with raw.open() as f:
        for line, data in enumerate(f, 1):
            sample = json.loads(data)
            if sample["permitted"] is False or sample["drive_source"] != "short":
                continue
            x, y, yaw = arrivals.TRANSFER.wheel.mobile.xy_yaw(sample["pose"])
            progress, side, heading = fit.project([x, y], yaw)
            evidence.append(dict(line=line, time_s=sample["sim_time_sec"], remaining_m=fit.length - progress,
                 side_m=side, heading_rad=heading, cmd=sample["drive_command"], velocity=sample["measured_twist"],
                 brake=fit.can_brake([x, y], yaw, sample["measured_twist"]), support=support(ground, wheels, x, y, yaw)))
    if not evidence:
        raise ValueError("The logged failure did not establish an actual permitted drive")
    return dict(id=r["id"], error=r["error"], commanded=len(evidence), last_permitted=evidence[-1],
                peak_speed_mps=max(q["velocity"][0] for q in evidence), samples=evidence)


def path_model(chosen, radius):
    return ForwardArc(tuple(chosen["path"][0]), chosen["arc_length_m"], chosen["curvature_m_inv"], radius)


def profile(park, curvature, length, ground, wheels):
    # Sample across the entire nominal wheel footprint, including the very last braking segment.
    fractions = np.linspace(0., 1., math.ceil(length / .025) + 1)
    data = [support(ground, wheels, *arc(park, curvature, (f-1.)*length)) for f in fractions]
    peaks = {k: max(abs(v[k]) for v in data) for k in arrivals.TRANSFER.wheel.mobile.SUPPORT_KEYS}
    terminal = [r for i, r in enumerate(data) if (1. - fractions[i]) * length <= .28]
    downhill = max([0., *(-r["rise_rad"] for r in terminal)])
    twist = max(abs(r["nonplanar_twist_rad"]) for r in terminal)
    # Late downhill and non-planar load make stationary convergence particularly sensitive.
    risk = max(peaks.values()) + .5 * (downhill + twist)
    return dict(risk=risk, peaks=peaks, final_downhill_rad=downhill, final_twist_rad=twist)


def options(park, cfg, ground, wheels):
    radius = cfg["minimum_turning_radius_m"]
    result = []
    for length in LENGTHS_M:
        for i in range(-CURVATURE_STEPS, CURVATURE_STEPS + 1):
            k = CURVATURE_FRACTION * i / (radius * CURVATURE_STEPS)
            if abs(k * length) >= math.pi / 2:
                continue
            start = arc(park, k, -length)
            if math.dist(start[:2], park[:2]) < 1.:
                continue
            try:
                facts = profile(park, k, length, ground, wheels)
            except ValueError:
                continue
            result.append(dict(curvature_m_inv=k, arc_length_m=length, start=start, terrain=facts))
    return sorted(result, key=lambda p: (p["terrain"]["risk"], abs(p["curvature_m_inv"]), p["arc_length_m"]))


def choose(park, cfg, grid, baseline, candidates):
    from .orchard_mobile_reserved_parking import reserves

    padded = footprint_rectangle(cfg["footprint"], pad=cfg["padding_m"])
    sample_m = min(.008, .5 * grid.config["resolution"])
    probes = []
    for candidate in candidates:
        k, length = candidate["curvature_m_inv"], candidate["arc_length_m"]
        if candidate["terrain"]["risk"] >= baseline["risk"] - .001:
            break
        n = math.ceil(length / sample_m)
        poses = [arc(park, k, -j*length/n) for j in range(n, -1, -1)]
        path = candidate | dict(path=poses)
        model = path_model(path, cfg["minimum_turning_radius_m"])
        if not np.allclose(model.goal, park, rtol=0., atol=1e-9):
            raise ValueError("A replacement route moved the physically checked stop")
        blockage = blocked_segment(grid, poses, padded)
        guard = reserves(grid, cfg, path) if blockage is None else {}
        probes.append(candidate | dict(blockage=blockage, reserves=guard))
        if guard and all(guard.values()):
            return dict(chosen=path, reserves=guard), probes
    return None, probes


def review(source, out):
    lock, physical = (source / n for n in ("roster.json", "verified_arrivals.json"))
    registered, actual = map(read, (lock, physical))
    rows = actual["rows"]
    if (actual["schema"] != arrivals.SCHEMA or len(rows) != 2 or any(r["passed"] for r in rows) or
            len({r["park_id"] for r in rows}) != 1 or actual["admissible"]):
        raise ValueError("A new route may only address this repeated physical pre-arm veto")
    cfg_path = source / rows[0]["id"] / "protocol.json"
    cfg = read(cfg_path)
    old = cfg["paths"]["ingress"]["chosen"]
    model = path_model(old, cfg["minimum_turning_radius_m"])
    layout, park = rows[0]["layout"], rows[0]["park_id"]
    survey = Path(registered["source_by_layout"][layout]).parent
    params, grid, stations, cat, sources = arrivals.native.load_layout(dict(checks={layout: str(survey)}), layout)
    scene = Path(read(cat)["source"])
    terrain_path, ground, wheels = registered_mesh(scene / "world.sdf", scene / "vehicle.sdf")
    if stations[park][2]["park"] != cfg["park"] or any(cfg[k] != params[k] for k in params):
        raise ValueError("Keep the exact map, footprint, and checked destination")
    logs = [source / r["id"] / "trial/nav_truth.jsonl" for r in rows]
    signed = actual["inputs"] | registered["inputs"] | sources | fingerprints([
        lock, physical, cfg_path, terrain_path, *logs, Path(__file__)])
    require_hashes(signed)
    baseline = profile(cfg["park"], old["curvature_m_inv"], old["arc_length_m"], ground, wheels)
    records = [dynamics(r, log, model, ground, wheels) for r, log in zip(rows, logs, strict=True)]
    ranked = options(cfg["park"], cfg, ground, wheels)
    selected, evaluated = choose(cfg["park"], cfg, grid, baseline, ranked)
    out.mkdir(exist_ok=False, parents=True)
    facts = out / "verified_trace_and_route.json"
    save(facts, dict(schema=SCHEMA, traces=records, baseline=baseline, candidate_options=len(ranked),
         checked_candidates=evaluated, selected=selected, inputs=signed,
         scope="Measured association only, not proof of cause. Reissue the same park only if a terrain-risk "
               "improving route passes the old footprint reserves; keep solver/braking/rest and egress unchanged."))
    if selected:
        signed |= fingerprints([facts])
        cases, files = [], []
        for r in registered["cases"]:
            original = source / r["id"] / "protocol.json"
            old_cfg = read(original)
            row = r | dict(id=r["id"] + "_terrain_route")
            folder = out / row["id"]
            folder.mkdir()
            p = folder / "protocol.json"
            save(p, old_cfg | dict(assignment=row, route_study=SCHEMA, paths=old_cfg["paths"] | dict(ingress=selected),
                                    inputs=signed | old_cfg["inputs"] | fingerprints([original])))
            files.append(p)
            cases.append(row)
        save(out / "roster.json", registered | dict(cases=cases, inputs=signed | fingerprints(files), route_study=SCHEMA,
             scope="Independent reissued drives to exactly the same registered stop, new route only. No arm or contact."))
    print(json.dumps(dict(remaining=[r["last_permitted"]["remaining_m"] for r in records], original_risk=baseline["risk"],
          screened=len(ranked), candidate=selected and {k: selected["chosen"][k] for k in ("curvature_m_inv", "arc_length_m", "terrain")})),
          flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=lambda v: Path(v).resolve())
    p.add_argument("--output", required=True, type=lambda v: Path(v).resolve())
    a = p.parse_args()
    review(a.source, a.output)
