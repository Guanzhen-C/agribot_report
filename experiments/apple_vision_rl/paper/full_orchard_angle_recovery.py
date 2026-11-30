"""Search new stem approaches at rejected original-orchard native stops."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import islice, product
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from . import full_orchard_ground_arm as ground_arm
from .approach_capture import fingerprints, require_hashes
from .full_orchard_clearance_retarget import project
from .full_orchard_ground_parks import HELD_LIMITS, SCHEMA, admissible, predicted_states
from .full_orchard_grouped_parks import round_interleave, station_key
from .full_orchard_rolling_campaign import FAILURES, same_park
from .full_orchard_teacher_hints import past_evidence
from .joint_stations import WOOD_BAND, read, save
from .mobile_map import Grid
from .park_reach_search import wheel_offset
from .terrain_replay import registered_mesh


PASS = [1]*4
HEIGHTS = (0., -.1, .18, -.36, .36, -.53, .56, -.64, .68)
AZIMUTHS = (0., .15, -.15, .4, -.4, .75, -.75, 1.15, -1.15, 1.58, -1.58, 1.9, -1.9)
ANGLES = tuple(sorted(product(AZIMUTHS, HEIGHTS), key=lambda a: abs(a[0])*.54+abs(a[1]+.1)))
MIN_EXPLORATION = 3


def angle_key(angle):
    return tuple(round(float(x), 4) for x in angle)


def observations(park):
    """Use checked stages, not a cheap IK screen, as historical evidence."""
    for entry in park.get("checked", []):
        row = entry.get("nominal", entry)
        if (angle := entry.get("angle")) and (labels := row.get("labels")) is not None:
            yield angle_key(angle), sum(v == 1 for v in labels)


def fresh_angles(history, width):
    available = {}
    for angle, progress in history:
        angle = angle_key(angle)
        available[angle] = max(available.get(angle, 0), progress)
    offsets = [(0., 0.), (.075, 0.), (-.075, 0.), (0., .075), (0., -.075),
               (.15, .1), (-.15, .1), (.15, -.1), (-.15, -.1)]
    seeds = sorted((a for a in available if available[a]), key=lambda a: (-available[a], abs(a[0])+abs(a[1])))[:3]
    nearby = [angle_key((a+da, e+de)) for da, de in offsets for a, e in seeds]
    # Keep broad angles even when an old nominal success gives many nearby hints.
    guided = [a for a in dict.fromkeys(nearby) if abs(a[0]) <= 1.9 and -.65 <= a[1] <= .7
              and (a not in available or available[a] > 0)][:width//3]
    novel = [a for a in ANGLES if a not in available and a not in guided]
    return [*guided, *novel[:max(0, width-len(guided))]]


def inspect_park(oracle, setup, site, park, side, limit):
    nominal, expected, *bounds = park["models"]
    bases = (nominal, expected, bounds[side])
    angles = [tuple(a) for a in park["angle_proposals"]]
    checked = []
    result = dict(park=park, estimated_base=nominal, measurement_gap_m=park["route_offset_m"],
                  terrain_based=True, checked=checked, perturbations_passing=0)
    hints = []
    for base in bases:
        setup(site, base)
        if not oracle.start_valid:
            return result | dict(state="stow_collision", contacts=oracle.start_contacts, ik_hints=hints)
        hints.append(oracle.screen_approaches(angles))
    scores = Counter(tuple(x["angle"]) for rows in hints for x in rows if x["error"] is None)
    guided = sorted(angles, key=lambda angle: -scores[angle])[:max(0, limit-MIN_EXPLORATION)]
    attempts = list(dict.fromkeys([*guided, *angles]))[:limit]
    for angle in attempts:
        row = dict(angle=angle)
        checked.append(row)
        for key, base in zip(("nominal", "expected", "arrival"), bases, strict=True):
            setup(site, base)
            row[key] = dict(base=base, **oracle.check(*angle))
            if row[key]["labels"] != PASS:
                break
        else:
            branches = [dict(base=p, labels=None) for p in bounds]
            branches[side] = row["arrival"]
            return result | dict(state="complete_chain_found", angle=angle, perturbations=branches,
                                 median_forecast=row["expected"], perturbations_passing=1, ik_hints=hints)
    return result | dict(state="unresolved_common_approach", ik_hints=hints)


def choose_sites(offered, limit):
    sectors = defaultdict(list)
    for row in offered:
        best = row["atlas_parks"][0]
        sectors[(best["prior_stage_prefix"] == 0, int(best["arc_m"]//75))].append(row)
    for rows in sectors.values():
        rows.sort(key=lambda r: (r["atlas_parks"][0]["rank_cost"], r["site"]))
    return list(islice(round_interleave(sectors), limit))


def propose(a):
    root = a.campaign
    route_path, inventory = root/"fixed_route.json", root/"route_fruit_inventory.json"
    cover_path = root/"stow_ranked_candidate_queue/preferred_coverage.json"
    receipt, route, inv, cover, terrain, catalog, frontier, coverage = map(
        read, (a.snapshot, route_path, inventory, cover_path, a.terrain, a.catalogue, a.frontier, a.coverage))
    ledger = Path(receipt["ledger"])
    data = read(ledger)
    if terrain.get("schema") != SCHEMA or any(k not in terrain for k in ("bias", "median", "heldout_peak")):
        raise ValueError("Use the signed calibrated terrain model, not its search or forecast reports")
    side = terrain["bias"]["perturbation"]
    median, peak = np.asarray(terrain["median"]), np.asarray(terrain["heldout_peak"])
    targets = {r["site"]:r for r in cover["rows"]}
    identities = lambda rows: {r["site"]:(r["tree"], r["socket_pose"]) for r in rows}
    if (median.shape != (6,) or peak.shape != (6,) or not np.all(np.isfinite([median, peak])) or
            (peak[[2, 3, 4]] > HELD_LIMITS).any() or side not in (0, 1) or len(route["waypoints"]) != 23 or
            [r["pose"] for r in inv["anchors"]] != route["waypoints"] or inv["anchors"] != cover["full_waypoints"] or
            identities(inv["rows"]) != identities(cover["rows"]) or
            identities(inv["rows"]) != identities(catalog["sites"]) or targets.keys() != data["sites"].keys()):
        raise ValueError("Require unchanged original fruit, terrain and twenty-three ordered waypoints")
    signed = fingerprints([a.snapshot, route_path, inventory, cover_path, a.terrain, a.catalogue,
                           a.frontier, a.coverage, ledger, Path(__file__)]) | catalog["fingerprints"]
    for record in (receipt, route, inv, cover, terrain, frontier, coverage, data):
        signed |= record["inputs"]
    visits, _, evidence = past_evidence(list(map(Path, receipt["runs"])), [])
    signed |= evidence
    failed = defaultdict(list)
    for row in visits:
        if row["status"] in FAILURES:
            failed[row["site"]].append(row["park"]["pose"])
    excluded = {r["site"] for r in frontier["rows"]} | set(a.exclude)
    excluded |= {s for s, r in data["sites"].items() if r["full_route"]}
    records = defaultdict(dict)
    prior = {Path(p) for p in coverage["inputs"] if Path(p).name == "arm_preflight.json"} | set(a.arm)
    for path in sorted(prior):
        report = read(path)
        if report["schema"] != ground_arm.ARM:
            raise ValueError(f"Not an original native arm receipt: {path}")
        signed |= report["inputs"] | fingerprints([path])
        for r in report["results"]:
            site = r["site"]
            if r["tree"] != targets[site]["tree"]:
                raise ValueError("Native receipt changed an original fruit identity")
            if site in excluded:
                continue
            for case in r["parks"]:
                park = case["park"]
                if any(same_park(park["pose"], old) for old in failed[site]):
                    continue
                history = records[site].setdefault(station_key(park), (park, []))[1]
                history.extend(observations(case))
    source = Path(route["source"])
    world, vehicle, nav = source/"world.sdf", source/"vehicle.sdf", source/"rdk/nav2.yaml"
    floor, mesh, wheels = registered_mesh(world, vehicle)
    grid = Grid.read(Path(route["map"]))
    wood_p = Path(catalog["wood_cache"])
    forest = read(wood_p)
    wood = replace(grid, pixels=grid.collision_projection(forest["vertices_in_world"], forest["triangles"], WOOD_BAND)[0])
    hull = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    clearance, samples = wheel_offset(vehicle), np.asarray(inv["samples"])
    anchors = [r["arc_m"] for r in inv["anchors"]]
    pivot, reach = np.asarray(cover["pivot_in_base"]), cover["distal_length_m"]+cover["allowance_m"]
    signed |= fingerprints([world, vehicle, nav, floor, grid.path, grid.image_path, wood_p])
    require_hashes(signed)

    available, vetoes = [], Counter()
    for site, by_park in sorted(records.items()):
        socket = targets[site]["socket_pose"]
        target = np.array(socket[:3])+Rotation.from_euler("xyz", socket[3:]).apply([0., 0., .02])
        parks = []
        for park, history in by_park.values():
            angles = fresh_angles(history, a.width)
            where = project(samples, park["arc_m"], park["pose"], anchors)
            if not where or len(angles) < MIN_EXPLORATION:
                vetoes["route_neighbourhood_or_no_fresh_angles"] += 1
                continue
            _, gap = where
            try:
                nominal, expected, bounds = predicted_states(mesh, wheels, clearance, park["pose"], median)
            except ValueError:
                vetoes["wheel_support"] += 1
                continue
            distances = admissible(park["pose"], [nominal, expected, bounds[side]], pivot, target, reach,
                                   peak, grid, wood, hull)
            if distances is None:
                vetoes["stock_wood_tilt_or_reach"] += 1
                continue
            progress = max((n for _, n in history), default=0)
            rank = (.14*(4-progress)+abs(distances[1]-.66*reach)+.075*gap)
            parks.append(park | dict(models=[nominal, expected, *bounds], route_offset_m=gap, rank_cost=rank,
                                     prior_stage_prefix=progress, angle_proposals=angles))
        if parks:
            best = sorted(parks, key=lambda p: (p["rank_cost"], station_key(p)))
            available.append(dict(site=site, tree=targets[site]["tree"], atlas_parks=best[:a.parks]))
    rows = choose_sites(available, a.limit)
    if not rows:
        raise ValueError("No eligible unclaimed stop with angles left to check")
    a.output.mkdir(parents=True, exist_ok=False)
    proposal = a.output/"ground_park_hypotheses.json"
    options = {r["site"]:r["atlas_parks"] for r in rows}
    later = [dict(site=r["site"], best_rank=r["atlas_parks"][0]["rank_cost"]) for r in available if r["site"] not in options]
    save(proposal, dict(schema=SCHEMA, inputs=signed, bias=terrain["bias"], rows=rows, sites=list(options),
                        remaining=later, vetoes=vetoes, scope="Exact original parks with new angles. Not a harvest result."))
    save(a.output/"coverage.json", cover | dict(inputs=signed | fingerprints([proposal]), rows=[
        r | dict(parks=options[r["site"]]) if r["site"] in options else r for r in cover["rows"]]))
    print(json.dumps(dict(sites=len(options), parks=sum(map(len, options.values())), remaining=len(later), vetoes=vetoes)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    prepare, inspect = sub.add_parser("propose"), sub.add_parser("arm")
    path = lambda value: Path(value).resolve()
    for child, fields in ((prepare, ("campaign", "snapshot", "terrain", "catalogue", "frontier", "coverage", "output")),
                          (inspect, ("proposal", "catalogue", "output"))):
        for field in fields:
            child.add_argument("--"+field, type=path, required=True)
        child.add_argument("--parks", type=int, choices=range(1, 5), default=1)
    prepare.add_argument("--arm", type=path, action="append", default=[])
    prepare.add_argument("--exclude", action="append", default=[])
    prepare.add_argument("--width", type=int, choices=range(12, 41), default=24)
    prepare.add_argument("--limit", type=int, choices=range(1, 1025), default=48)
    inspect.add_argument("--site", action="append", default=[])
    inspect.add_argument("--angles", type=int, choices=range(4, 25), default=9)
    args = p.parse_args()
    if args.mode == "propose":
        propose(args)
    else:
        with patch.object(ground_arm, "inspect_park", inspect_park):
            ground_arm.run(args)


if __name__ == "__main__":
    main()
