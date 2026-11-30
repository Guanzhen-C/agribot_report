"""Screen at the stem as well as the staging pose before an unchanged loaded chain."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

from . import full_orchard_ground_arm as ground_arm
from .approach_capture import fingerprints, require_hashes
from .full_orchard_angle_recovery import PASS, angle_key, observations
from .full_orchard_ground_parks import SCHEMA
from .full_orchard_grouped_parks import station_key
from .joint_stations import read, save


AZIMUTHS = (0., -.32, .32, -.72, .72, -1.12, 1.12, -1.52, 1.52, -1.92, 1.92, -2.38, 2.38)
ELEVATIONS = (0., -.21, .22, -.43, .44, -.62, .65)
TERMINAL_ANGLES = tuple(product(AZIMUTHS, ELEVATIONS))


def fresh(cases):
    seen = {a for case in cases for a, _ in observations(case)}
    return [a for a in TERMINAL_ANGLES if angle_key(a) not in seen]


def inspect_park(oracle, setup, site, park, side, limit):
    from .chain_oracle import NoPlan, SCREEN_IK_SEC, frame_at_grasp

    nominal, expected, *bounds = park["models"]
    bases = (nominal, expected, bounds[side])
    angles = [tuple(a) for a in park["terminal_angles"]]
    found, full = [], []
    result = dict(park=park, estimated_base=nominal, measurement_gap_m=park["route_offset_m"],
                  terrain_based=True, checked=full, perturbations_passing=0, terminal_screens=found)
    for base in bases:
        setup(site, base)
        if not oracle.start_valid:
            return result | dict(state="stow_collision", contacts=oracle.start_contacts)
        screen = []
        previous = oracle.ik_sec
        oracle.ik_sec = SCREEN_IK_SEC
        try:
            for angle in angles:
                try:
                    _, quat = frame_at_grasp(oracle.grasp, oracle.shoulder, oracle.stem, *angle)
                    oracle.ik(oracle.grasp, quat, oracle.start)
                    screen.append(angle)
                except NoPlan:
                    continue
        finally:
            oracle.ik_sec = previous
        found.append(screen)
        # Missing the cheap IK request is not proof of infeasibility.
        if len(found) == 1 and not screen:
            break
        angles = list(dict.fromkeys([*screen, *angles[:4]]))
    scores = Counter(a for tests in found for a in tests)
    options = sorted(scores, key=lambda a: (-scores[a], abs(a[0])+.4*abs(a[1])))
    if not options:
        options = [min(map(tuple, park["terminal_angles"]), key=lambda a: abs(a[0])+abs(a[1]))]
    for angle in options[:limit]:
        attempt = dict(angle=angle)
        full.append(attempt)
        for name, pose in zip(("nominal", "expected", "arrival"), bases, strict=True):
            setup(site, pose)
            attempt[name] = dict(base=pose, **oracle.check(*angle))
            if attempt[name]["labels"] != PASS:
                break
        else:
            branch = [dict(base=p, labels=None) for p in bounds]
            branch[side] = attempt["arrival"]
            return result | dict(state="complete_chain_found", angle=angle, perturbations=branch,
                                 median_forecast=attempt["expected"], perturbations_passing=1)
    return result | dict(state="unresolved_common_approach")


def prepare(diagnosis, coverage_path, out):
    source, cover = read(diagnosis), read(coverage_path)
    signed = source["inputs"] | cover["inputs"] | fingerprints([diagnosis, coverage_path, Path(__file__)])
    require_hashes(signed)
    cases = [r for r in source["results"] if any(p["status"]=="colliding_geometric_answer" for p in r["probes"])]
    by_site = {r["site"]:r for r in cover["rows"]}
    rows, side, seen = [], None, set()
    cache = {}
    for case in cases:
        site = case["site"]
        path = Path(case["origin"])
        if path not in cache:
            raw = read(path)
            if raw["basis"] != SCHEMA:
                raise ValueError("Expected registered terrain evidence")
            relevant = {r["site"]:r for r in raw["results"]}
            original_park, = [r["park"] for r in relevant[site]["parks"] if r["park"]["pose"] == case["park"]]
            pins = [Path(p) for p in raw["inputs"] if Path(p).name=="ground_park_hypotheses.json"]
            registered = [(p, read(p)) for p in pins]
            proposal, ground = next(((p, g) for p, g in registered if any(
                r["site"] == site and original_park in r["atlas_parks"] for r in g["rows"])), (None, None))
            if ground is None:
                raise ValueError("Evidence does not describe the unchanged sealed original park")
            bias = ground["bias"]
            if side is None:
                side = bias
            if side["perturbation"] != bias["perturbation"]:
                raise ValueError("Do not change the measured arrival direction")
            signed |= raw["inputs"] | fingerprints([path, proposal])
            cache[path] = relevant, {r["site"]:r["atlas_parks"] for r in ground["rows"]}
        relevant, registered_parks = cache[path]
        row = relevant[site]
        jobs = [r for r in row["parks"] if r["park"]["pose"] == case["park"]]
        result, = jobs
        park = result["park"]
        key = site, station_key(park)
        if key in seen or row["tree"] != by_site[site]["tree"] or park not in registered_parks[site]:
            raise ValueError("Unexpected original fruit/park identity")
        seen.add(key)
        rows.append(dict(site=site, tree=row["tree"], atlas_parks=[park | dict(terminal_angles=fresh(jobs))]))
    if not rows or len({r["site"] for r in rows}) != len(rows):
        raise ValueError("Require distinct diagnosed fruit from the preliminary geometry probes")
    require_hashes(signed)
    out.mkdir(parents=True, exist_ok=False)
    proposal = out/"ground_park_hypotheses.json"
    parks = {r["site"]:r["atlas_parks"] for r in rows}
    save(proposal, dict(schema=SCHEMA, inputs=signed, bias=side, sites=list(parks), rows=rows,
                        scope="Retest native contacts at original verified parking hypotheses, planning only."))
    save(out/"coverage.json", cover | dict(inputs=signed | fingerprints([proposal]), rows=[
        r | dict(parks=parks[r["site"]]) if r["site"] in parks else r for r in cover["rows"]]))
    print(json.dumps(dict(sites=len(rows), fresh_per_site=[len(r["atlas_parks"][0]["terminal_angles"]) for r in rows])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="mode", required=True)
    prep, arm = subs.add_parser("prepare"), subs.add_parser("arm")
    for sub, fields in ((prep, ("diagnosis", "coverage", "output")), (arm, ("proposal", "catalogue", "output"))):
        for field in fields:
            sub.add_argument("--"+field, type=lambda x: Path(x).resolve(), required=True)
    arm.add_argument("--site", action="append", default=[])
    arm.add_argument("--parks", type=int, choices=[1], default=1)
    arm.add_argument("--angles", type=int, choices=range(1, 13), default=7)
    a = p.parse_args()
    if a.mode == "prepare":
        prepare(a.diagnosis, a.coverage, a.output)
    else:
        with patch.object(ground_arm, "inspect_park", inspect_park):
            ground_arm.run(a)
