"""Reuse actual accepted development stops for camera and exact-arm qualification."""

import argparse
from collections import defaultdict
import math
from pathlib import Path

from . import orchard_solver_transfer as transfer
from . import orchard_wheel_friction_axis as wheel
from .approach_capture import fingerprints, require_hashes
from .heldout_results import unique
from .joint_stations import read, save
from .orchard_confirmation_qualification import FIXED_RULE


SCHEMA = "measured-development-stop-camera-arm-v98"


def base_at_end(trial, verified):
    mission, trace = trial/"mission.json", trial/"nav_truth.jsonl"
    m = read(mission)
    if not verified["passed"] or m["physical_can"]:
        raise ValueError("Recover a measured settled pose only from an accepted simulation stop")
    event = unique(m["events"], "registered_arc_brake", phase="mobile_to_pickup")
    t0 = event["source_stamp_sec"]
    take = wheel.passive_window(wheel.records(trace), t0, t0+wheel.MONITOR_S)[-1]
    pose = take["pose"]
    xy, yaw = pose[:2], wheel.mobile.xy_yaw(pose)[2]
    park = m["manifest"]["mobile_research"]["park"]
    e = verified["evidence"]
    if (not math.isclose(math.dist(park[:2], xy), e["position_error_m"], abs_tol=1e-9) or
            not math.isclose(math.remainder(yaw-park[2], math.tau), e["heading_error_rad"], abs_tol=1e-9)):
        raise ValueError("The end pose no longer reproduces the original measured stop")
    return pose, fingerprints([mission, trace])


def prepare(solver, audit, output):
    lock = solver/"roster.json"
    p, a = read(lock), read(audit)
    if p["schema"] != transfer.SCHEMA or a["schema"] != transfer.SCHEMA:
        raise ValueError("Use the route-lock and its independent stopping audit")
    signed = p["inputs"] | a["inputs"] | fingerprints([lock, audit, Path(__file__)])
    require_hashes(signed)
    groups = defaultdict(dict)
    for r in a["rows"]:
        if r["repeat"] == 1 and r["passed"]:
            groups[r["park_id"]][r["iterations"]] = r
    selected = {tag: g for tag,g in groups.items() if set(g) == {transfer.LOW, transfer.HIGH}}
    if not selected:
        raise ValueError("Neither tier has a common observed stop")
    proposals = read(solver.parent/"proposals/admission_proposals.json")
    output.mkdir(exist_ok=False, parents=True)
    table = {}
    for file in map(Path, proposals["nominations"]):
        n = read(file)
        catalogue = Path(n["catalogue"])
        group = read(catalogue)["layout"]
        exports, local = [], signed | n["inputs"] | fingerprints([file,catalogue])
        for r in n["rows"]:
            subset = {}
            for tag in set(r["parks"]) & selected.keys():
                g = selected[tag]
                if any((q["layout"],q["tree"],q["site"]) != (group,r["tree"],r["site"]) for q in g.values()):
                    raise ValueError("Do not move a measured pose to another orchard geometry or fruit")
                poses = []
                for m in (transfer.LOW, transfer.HIGH):
                    run = solver / g[m]["id"] / "trial"
                    pose, inputs = base_at_end(run, g[m])
                    poses.append(pose)
                    local |= inputs
                subset[tag] = r["parks"][tag] | dict(base=poses[0], bases=poses)
                table[tag] = dict(layout=group, tree=r["tree"], site=r["site"], poses=poses)
            if subset:
                exports.append(r | dict(parks=subset, selected={
                    k: sorted(subset) if k == FIXED_RULE else [] for k in n["policies"]}))
        if exports:
            out = output/group
            out.mkdir()
            part = out/"nominations.json"
            require_hashes(local)
            save(part, n | dict(rows=exports, inputs=local,
                 scope="Passive camera and MoveIt only, at both actual accepted drive endpoints. "
                       "Nominal action order uses the original approach prior; no post-harvest selection."))
            signed |= local | fingerprints([part])
    if set(table) != set(selected):
        raise ValueError("An accepted driven park lost its original nominal identity")
    save(output/"protocol.json", dict(schema=SCHEMA, inputs=signed, parks=table))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("solver", "audit", "output"):
        p.add_argument("--"+k, type=lambda q: Path(q).resolve(), required=True)
    a = p.parse_args()
    prepare(a.solver, a.audit, a.output)
