"""Rank original full-route parks with planning-only checks of the loaded arm chain."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .anchored_reach import planning_session
from .approach_capture import fingerprints, require_hashes
from .full_orchard_batch_queue import shortlist
from .full_orchard_collect import ordered_passages, read_trace
from .full_orchard_coverage import SCHEMA as COVERAGE
from .full_orchard_stow_preflight import parked_appearance
from .joint_stations import read, save
from .park_reach_search import SEARCH_ANGLES, Wood


SCHEMA = "stock-orchard-full-route-arm-preflight-v1"
MAX_MEASURED_GAP_M = 1.
PERTURBATIONS = ((-.075, -.06), (.075, .06))


def qualify(oracle, maximum, preferred=()):
    if not oracle.start_valid:
        return dict(state="stow_collision", contacts=oracle.start_contacts, checked=[])
    coarse = list(dict.fromkeys([*map(tuple, preferred), *SEARCH_ANGLES]))
    hints = oracle.screen_approaches(coarse)
    failed = {tuple(h["angle"]) for h in hints if h["error"] is not None}
    coarse.sort(key=lambda a: (a not in preferred, a in failed))
    attempts = []
    for angle in coarse[:maximum]:
        result = oracle.check(*angle)
        attempts.append(dict(angle=angle, **result))
        if result["labels"] == [1, 1, 1, 1]:
            return dict(state="complete_chain_found", angle=angle, checked=attempts, ik_hints=hints)
    return dict(state="unresolved_in_planning_budget", checked=attempts, ik_hints=hints)


def prefer_options(coverage, results):
    by_site = {r["site"]: r for r in results}
    rows = []
    for row in coverage["rows"]:
        passing = by_site.get(row["site"], {}).get("passing", [])
        if passing:
            row = row | dict(parks=[p["park"] for p in passing],
                             loaded_preflight_options=len(passing))
        rows.append(row)
    return coverage | dict(rows=rows, loaded_preflight_eligible=sorted(
        r["site"] for r in results if r["passing"]))


def local_fruit(sites, target, base, activated, removed=()):
    origin = np.asarray(base[:2])
    return [r for r in sites if r["site"] == target or
            (r["site"] in activated and r["site"] not in removed and
             np.max(np.abs(r["socket_pose"][:2]-origin)) <= 1.46 and
             r["socket_pose"][2] <= 1.70)]


def run(coverage_path, catalog_path, reference, destination, sites, excluded, count, parks, angles):
    coverage, catalog = read(coverage_path), read(catalog_path)
    observed_path, trace = reference/"verified_collection.json", reference/"nav_truth.jsonl"
    observed = read(observed_path)
    waypoint_path = reference/"mission.json"
    signed = coverage["inputs"] | catalog["fingerprints"] | observed["inputs"] | fingerprints(
        [coverage_path, catalog_path, observed_path, trace, waypoint_path,
         Path(__file__), Path(__file__).with_name("chain_oracle.py")])
    require_hashes(signed)
    trace_rows = read_trace(trace)
    fixed = [r["pose"] for r in coverage["full_waypoints"]]
    manifest = read(waypoint_path)["manifest"]
    if (coverage["schema"] != COVERAGE or not observed["full_route"] or
            [r["waypoint"] for r in coverage["full_waypoints"]] != list(range(1, 24)) or
            manifest["fixed_route_points"] != fixed or
            len(ordered_passages(trace_rows, fixed)) != 23):
        raise ValueError("Use the original 23-point coverage and a complete odometry witness")
    registered = {r["site"]: r for r in catalog["sites"]}
    candidates = {r["site"]: r for r in coverage["rows"]}
    if (len(candidates) != len(coverage["rows"]) or registered.keys() != candidates.keys() or
            any((r["tree"], r["socket_pose"]) != (registered[k]["tree"], registered[k]["socket_pose"])
                for k, r in candidates.items())):
        raise ValueError("Preflight coverage must preserve the original fruit anchors and identifiers")
    poses = np.asarray([t["pose"] for t in trace_rows if t["permitted"]])
    index = cKDTree(poses[:, :2])
    forest = Wood(read(Path(catalog["wood_cache"])))
    if min(count, parks, angles) < 1:
        raise ValueError("Use positive site, park and angle budgets")
    excluded = set(excluded) | {row["site"] for row in observed["captures"]}
    sites = sites or shortlist([r for r in coverage["rows"] if r.get("stow_preferred_rank", 0) is not None],
                              excluded, count)
    if not sites or len(sites) != len(set(sites)) or any(
            s in excluded or s not in candidates or not candidates[s]["parks"] for s in sites):
        raise ValueError("Choose distinct unresolved original fruit with candidate stops")

    destination.mkdir(parents=True, exist_ok=False)
    results, calibration, receipts = [], [], []
    save(destination/"registration.json", dict(schema=SCHEMA, source=str(coverage_path), inputs=signed,
         sites=sites, candidate_parks_per_site=parks, full_checks_per_park=angles,
         scope="Offline MoveIt only. Pose estimates and collision checks are not Gazebo pickup observations."))
    stock = {s for s in registered if s.startswith("harvest_apple_")}
    reference_actors = stock | set(manifest.get("training_fruit_sites", {}).values())
    # In the unmodified orchard only the stock actors and promoted fruit have collision bodies.
    candidates_actors = stock | set(sites)
    with planning_session(destination, catalog) as oracle:
        def setup(site, base, actors, removed=()):
            xyz, faces = forest.near(base)
            nearby = local_fruit(catalog["sites"], site, base, actors, removed)
            oracle.configure(base, xyz, faces.tolist(), nearby, site)

        removed = []
        for example in observed["captures"]:
            site, base = example["site"], example["actual_base_in_world"]
            harvest = reference/"episodes"/site/"harvest.json"
            require_hashes(read(reference/"episodes"/site/"accepted.json")["inputs"])
            signed |= fingerprints([harvest])
            preferred = tuple((e["azimuth_rad"], e["elevation_rad"]) for e in read(harvest)["events"]
                              if e["event"] == "candidate_checked" and e.get("status") == "reachable")
            setup(site, base, reference_actors, removed)
            cal = dict(site=site, base=base, removed_from_branches=list(removed), **qualify(oracle, angles, preferred))
            calibration.append(cal)
            removed.append(site)
            print(json.dumps(dict(calibration=site, state=cal["state"])), flush=True)
        receipts.append(destination/"calibration.json")
        save(receipts[-1], dict(observed=calibration))

        for site in sites:
            outcomes = []
            for park in candidates[site]["parks"][:parks]:
                base, gap = parked_appearance(park["pose"], poses, index)
                row = dict(park=park, estimated_base=base, measurement_gap_m=gap)
                outcomes.append(row)
                if gap > MAX_MEASURED_GAP_M:
                    row["state"] = "unresolved_missing_nearby_odometry"
                    continue
                setup(site, base, candidates_actors)
                row.update(qualify(oracle, angles))
                if row["state"] != "complete_chain_found":
                    continue
                _, _, yaw = park["pose"]
                perturbations = []
                for along, dyaw in PERTURBATIONS:
                    dx, dy, _ = Rotation.from_euler("z", yaw).apply([along, 0., 0.])
                    shifted, other_gap = parked_appearance(
                        [base[0]+dx, base[1]+dy, yaw+dyaw], poses, index)
                    if other_gap <= MAX_MEASURED_GAP_M:
                        setup(site, shifted, candidates_actors)
                        check = oracle.check(*row["angle"])
                    else:
                        check = dict(labels=None, reason="No nearby measured attitude")
                    perturbations.append(dict(base=shifted, gap_m=other_gap, **check))
                row.update(perturbations=perturbations, perturbations_passing=sum(
                    v["labels"] == [1, 1, 1, 1] for v in perturbations))
            passing = [p for p in outcomes if p["state"] == "complete_chain_found"]
            passing.sort(key=lambda p: (-p["perturbations_passing"], p["measurement_gap_m"]))
            results.append(dict(site=site, tree=candidates[site]["tree"], parks=outcomes, passing=passing))
            receipts.append(destination/f"station_{len(results):04d}.json")
            save(receipts[-1], results[-1])
            print(json.dumps(dict(site=site, passing=len(passing), states=Counter(p["state"] for p in outcomes))),
                  flush=True)

    require_hashes(signed)
    evidence = destination/"arm_preflight.json"
    save(evidence, dict(schema=SCHEMA, inputs=signed | fingerprints(receipts), calibration=calibration, results=results,
         actor_sites=sorted(candidates_actors), reference_actor_sites=sorted(reference_actors),
         scope="Static original wood, promoted fruit collisions, loaded retreat, first-slot tray transfer and stow. A missing "
               "path under this finite budget does not prove an original apple is inaccessible. No camera, "
               "vehicle parking, controller actuation, contacts, custody or training data are measured here."))
    checked = prefer_options(coverage, results)
    save(destination/"qualified_coverage.json", checked | dict(inputs=signed | fingerprints([evidence])))
    print(json.dumps(dict(sites=len(results), potentially_pickable=len(checked["loaded_preflight_eligible"]))),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("coverage", "catalogue", "reference", "output"):
        parser.add_argument("--"+arg, type=lambda s: Path(s).resolve(), required=True)
    parser.add_argument("--site", action="append", default=[])
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--parks", type=int, default=2)
    parser.add_argument("--angles", type=int, default=10)
    args = parser.parse_args()
    run(args.coverage, args.catalogue, args.reference, args.output, args.site, args.exclude,
        args.count, args.parks, args.angles)
