"""Expand the stock orchard's parking search around proven, directed vehicle lanes."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_atlas_retry import retry_candidates
from .full_orchard_collect import ordered_passages, read_trace
from .full_orchard_coverage import SCHEMA as COVERAGE
from .full_orchard_dataset import SCHEMA as LEDGER
from .full_orchard_park_atlas import SCHEMA as ATLAS, park_key, shortlist, shoulder_positions
from .full_orchard_rolling_campaign import FAILURES, LEAD_M, lane_clear, lane_gap, lane_index, same_park
from .full_orchard_route import SCHEMA as INVENTORY
from .full_orchard_teacher_hints import arm_reports, arrival_sign, past_evidence
from .joint_stations import read, save
from .mobile_map import Grid


SCHEMA = "original-orchard-extended-measured-lane-v1"
ABSENT = "no_new_clear_supported_pose_in_lattice"
OFFSETS = tuple(round(i*.075, 5) for i in range(-16, 17))
HEADINGS = (0., -.13, .13)


def extended_stations(center, old_offsets):
    variants = np.asarray([(side, turn) for side in OFFSETS for turn in HEADINGS
                           if turn or not any(abs(side-o) < 1e-6 for o in old_offsets)])
    rows = np.repeat(np.asarray(center, dtype=float), len(variants), axis=0)
    lateral, heading = np.tile(variants, (len(center), 1)).T
    rows[:, 1] -= lateral*np.sin(rows[:, 3])
    rows[:, 2] += lateral*np.cos(rows[:, 3])
    rows[:, 3] = (rows[:, 3]+heading+np.pi)%(2*np.pi)-np.pi
    return rows, lateral, heading


def arrival_positions(positions, signed_offset):
    along = positions.copy()
    along[:, 1] += signed_offset*np.cos(along[:, 3])
    along[:, 2] += signed_offset*np.sin(along[:, 3])
    return along


def geometric_candidates(indices, target, nominal, arrival, gaps, stretch, allowance, gap_limit):
    indices = np.asarray(indices, dtype=int)
    planned = np.linalg.norm(nominal[indices]-target, axis=1)
    observed = np.linalg.norm(arrival[indices]-target, axis=1)
    keep = (np.maximum(planned, observed) <= stretch+allowance) & (gaps[indices] <= gap_limit)
    return indices[keep], planned[keep], observed[keep]


def select_diverse(indices, stations, offsets, turns, distances, actual, gaps, stretch,
                   tested, failed, passes, checks, maximum=5):
    cost = (.55*np.abs(distances-.76*stretch)+.65*np.abs(actual-.76*stretch) +
            .12*np.abs(offsets[indices])+.08*np.abs(turns[indices])+.15*gaps[indices])
    chosen, evaluated = [], 0
    for rank in np.argsort(cost, kind="stable"):
        i = int(indices[rank])
        arc, *pose = stations[i].tolist()
        if (park_key(pose) in tested or any(same_park(pose, old) for old in failed) or
                any(math.dist(pose[:2], row["pose"][:2]) <= .13 and
                    abs(math.remainder(pose[2]-row["pose"][2], math.tau)) <= .08 for row in chosen)):
            continue
        if evaluated >= checks:
            break
        evaluated += 1
        gap = passes(i, pose)
        if gap is None:
            continue
        chosen.append(dict(arc_m=arc, pose=pose, lateral_m=float(offsets[i]), sample_index=i,
                           heading_delta_rad=float(turns[i]), spatial_shoulder_distance_m=float(distances[rank]),
                           estimated_arrival_reach_m=float(actual[rank]), measurement_gap_m=gap,
                           rank_cost=float(cost[rank]), family=SCHEMA))
        if len(chosen) == maximum:
            break
    return chosen, evaluated


def run(args):
    campaign = args.campaign
    fixed, inv_file = campaign/"fixed_route.json", campaign/"route_fruit_inventory.json"
    route, original, coverage, atlas, ledger = map(read, (fixed, inv_file, args.coverage, args.atlas, args.ledger))
    ids = {r["site"]: (r["tree"], r["socket_pose"]) for r in original["rows"]}
    baseline = {r["site"]: r for r in atlas["sites"]}
    anchors = original["anchors"]
    if ((original["schema"], coverage["schema"], atlas["schema"], ledger["schema"]) != (INVENTORY, COVERAGE, ATLAS, LEDGER) or
            len(anchors) != 23 or coverage["full_waypoints"] != anchors or
            route["waypoints"] != [r["pose"] for r in anchors] or
            ids != {r["site"]: (r["tree"], r["socket_pose"]) for r in coverage["rows"]} or
            baseline.keys() != ids.keys() or ledger["sites"].keys() != ids.keys()):
        raise ValueError("Use the unchanged orchard map, tree identities and original 23-point route")
    signed = original["inputs"] | route["inputs"] | coverage["inputs"] | atlas["inputs"] | ledger["inputs"]
    traces = []
    required = [fixed, inv_file, args.coverage, args.atlas, args.ledger, Path(__file__)]
    for folder in args.reference:
        raw, receipt = folder/"nav_truth.jsonl", folder/"verified_collection.json"
        trace, proof = read_trace(raw), read(receipt)
        if not proof["full_route"] or len(ordered_passages(trace, route["waypoints"])) != 23:
            raise ValueError("Fit support from completed, actually driven original orchard routes")
        signed |= proof["inputs"]
        required.extend([raw, receipt])
        traces.append(trace)

    visits, arrivals, actual = past_evidence(args.run, args.calibrate_run)
    bias = arrival_sign(arrivals)
    reports, arm = arm_reports(args.arm)
    confirmed, _, _ = retry_candidates(reports, visits, bias["perturbation"])
    known = {r["site"] for r in confirmed if r["passing"]}
    tested = {r["site"]: {park_key(x["park"]["pose"]) for x in r["parks"]} for r in confirmed}
    failed = defaultdict(list)
    for visit in visits:
        if visit["status"] in FAILURES:
            failed[visit["site"]].append(visit["park"]["pose"])

    nav = Path(route["source"])/"rdk/nav2.yaml"
    grid = Grid.read(Path(route["map"]))
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    signed |= actual | arm | fingerprints([*required, nav, grid.path, grid.image_path])
    require_hashes(signed)

    center = np.asarray(original["samples"][::2])
    station_dist = np.asarray([r["arc_m"] for r in anchors])
    span = LEAD_M+.35
    center = center[(center[:, 0] > span) & (np.min(abs(center[:, :1]-station_dist), axis=1) > span)]
    positions, offsets, turns = extended_stations(center, coverage["lateral_offsets_m"])
    measured = np.asarray([r["pose"] for trace in traces for r in trace if r["permitted"]])
    pivot = coverage["pivot_in_base"]
    nominal, gap = shoulder_positions(positions, measured, pivot)
    arrival, _ = shoulder_positions(arrival_positions(positions, bias["median_m"]), measured, pivot)
    index, headings = lane_index(traces)
    verified_map = {}

    def check(i, pose):
        if i not in verified_map:
            near = lane_gap(index, headings, pose)
            verified_map[i] = near if near is not None and near <= args.lane_gap and lane_clear(grid, footprint, pose) else None
        return verified_map[i]

    stretch, allowance = coverage["distal_length_m"], coverage["allowance_m"]
    sockets = np.asarray([r["socket_pose"] for r in coverage["rows"]])
    grasp = sockets[:, :3]+Rotation.from_euler("xyz", sockets[:, 3:]).apply([0., 0., .02])
    neighbours = cKDTree(nominal).query_ball_point(grasp, stretch+allowance, return_sorted=True)
    ignored = set(args.exclude)
    rows, screening = [], []
    for fruit, target, neighbours_at_site in zip(coverage["rows"], grasp, neighbours, strict=True):
        site = fruit["site"]
        previous = baseline[site]["status"]
        old = tested.get(site, set())
        parked = []
        reason = ("captured_on_verified_route" if ledger["sites"][site]["full_route"] else
                  "pending_previous_native_plan" if site in known else "not_in_this_batch" if site in ignored else None)
        checks = geometry = 0
        if reason is None:
            inds, nominal_d, expected_d = geometric_candidates(neighbours_at_site, target, nominal, arrival,
                                              gap, stretch, allowance, args.lane_gap)
            geometry = len(inds)
            parked, checks = select_diverse(inds, positions, offsets, turns, nominal_d, expected_d, gap,
                                   stretch, old, failed[site], check, args.check_budget)
            reason = "untested_candidate_poses" if parked else "not_resolved_by_extended_sampling"
        screening.append(dict(site=site, tree=fruit["tree"], status=reason, baseline=previous, geometry=geometry,
                              checked=checks, prior_arm_tested_poses=len(old), atlas_parks=parked,
                              sector=int(np.searchsorted(station_dist, parked[0]["arc_m"], side="right")) if parked else None))
        rows.append(fruit | dict(parks=parked) if parked else fruit)

    missing = [r for r in screening if r["baseline"] == ABSENT]
    first = shortlist(missing, args.limit)
    remaining = shortlist([r for r in screening if r["baseline"] != ABSENT], args.limit-len(first))
    summary = dict(fruit=len(rows), lattice_count=len(positions), checked_unique_stations=len(verified_map),
                   possible_stations=sum(g is not None for g in verified_map.values()),
                   previously_missing=len(missing), recovered_by_sampling=sum(bool(r["atlas_parks"]) for r in missing),
                   status=dict(Counter(r["status"] for r in screening)), selected=len(first)+len(remaining),
                   priority_previously_missing=len(first))
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = args.output/"extended_atlas.json"
    save(receipt, dict(schema=SCHEMA, summary=summary, inputs=signed, bias=bias, sites=screening,
                       next_batch=first+remaining, scope="New sampled parks, not grasp certification. "
                       "An unsampled or empty site is still unresolved; no fruit is declared physically unreachable."))
    save(args.output/"coverage.json", coverage | dict(rows=rows, inputs=signed | fingerprints([receipt])))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda value: Path(value).resolve()
    for key in ("campaign", "coverage", "atlas", "ledger", "output"):
        p.add_argument("--"+key, type=path, required=True)
    for key in ("reference", "run", "calibrate-run", "arm"):
        p.add_argument("--"+key, type=path, action="append", required=True)
    p.add_argument("--exclude", action="append", default=[])
    p.add_argument("--limit", type=int, default=140)
    p.add_argument("--check-budget", type=int, default=100)
    p.add_argument("--lane-gap", type=float, default=.35)
    args = p.parse_args()
    if not (1 <= args.limit <= 300 and 12 <= args.check_budget <= 300 and .1 <= args.lane_gap <= .4):
        p.error("Use bounded atlas sampling and support on the measured lanes")
    run(args)
