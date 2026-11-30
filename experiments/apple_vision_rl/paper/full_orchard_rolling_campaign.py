"""Schedule bounded real Gazebo passes from arm and completed-lane evidence."""

import argparse
from collections import Counter, defaultdict
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import shutil

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_arm_preflight import SCHEMA as ARM
from .full_orchard_campaign import isolated_command
from .full_orchard_collect import MAX_BATCH_WITH_UNLOAD, MIN_FREE_BYTES, ordered_passages, read_trace
from .full_orchard_coverage import SCHEMA as COVERAGE
from .full_orchard_dataset import audit_run, build
from .full_orchard_park_atlas import park_key
from .joint_stations import read, save
from .mobile_map import Grid, blocked_segment


PHASE = re.compile(r"collection_(\d{3})")
LEAD_M = 1.6
FAILURES = {"approach_aborted", "arrived_without_capture", "pick_refused"}


def visit_status(plan, mission, captured, refused):
    arrived = {e["leg"] for e in mission["events"] if e["event"] == "collection_leg_verified"}
    started = {int(m[1]) for e in mission["events"] if (m := PHASE.fullmatch(e.get("phase") or ""))}
    picks = {r["site"]: r for r in captured}
    refusals = {r["site"]: r for r in refused}
    visits = []
    for number, leg in enumerate(plan["legs"], 1):
        stop = leg["harvest"]
        if not stop:
            continue
        park = {k: v for k, v in stop.items() if k not in {"sites", "lead_in", "rejoin"}}
        for site in stop["sites"]:
            if site in picks:
                status = "captured_full_route" if picks[site]["route_complete"] else "captured_partial_route"
            elif site in refusals:
                status = "pick_refused"
            elif number in arrived:
                status = "arrived_without_capture"
            elif number in started:
                status = "approach_aborted"
            else:
                status = "not_attempted"
            reason = refusals.get(site, {}).get("error")
            if not reason and status in FAILURES:
                reason = mission.get("error")
            visits.append(dict(site=site, leg=number, park=park, status=status, reason=reason))
    if (set(picks) | set(refusals)) - {r["site"] for r in visits}:
        raise ValueError("A drive recorded fruit not present in its capture plan")
    return visits


def audit_terminal(run):
    authority = read(run/"capture_protocol.json")
    mission = read(run/"mission.json")
    if mission["status"] not in ("complete_route", "failed"):
        raise ValueError(f"Only completed or stopped collection runs may enter the queue: {run}")
    plan_path = Path(authority["plan"])
    plan = read(plan_path)
    captures, refused, signed = audit_run(run)
    if mission["status"] == "complete_route" and not (run/"verified_collection.json").is_file():
        raise ValueError(f"The complete-route digest is missing: {run}")
    trace = read_trace(run/"nav_truth.jsonl")
    if not any(row["permitted"] for row in trace):
        raise ValueError(f"No actual driving witness: {run}")
    visits = [v | dict(run=str(run)) for v in visit_status(plan, mission, captures, refused)]
    return visits, signed | fingerprints([plan_path])


def same_park(a, b):
    return math.dist(a[:2], b[:2]) <= .10 and abs(math.remainder(a[2]-b[2], math.tau)) <= .12


def lane_index(traces):
    poses = np.asarray([r["pose"] for trace in traces for r in trace if r["permitted"]])
    if not len(poses):
        raise ValueError("The lane reference contains no driven samples")
    return cKDTree(poses[:, :2]), Rotation.from_quat(poses[:, 3:]).as_euler("xyz")[:, 2]


def lane_gap(index, headings, park):
    distances, hits = index.query(park[:2], k=min(index.n, 32))
    for gap, i in zip(np.atleast_1d(distances), np.atleast_1d(hits), strict=True):
        if abs(math.remainder(float(headings[i])-park[2], math.tau)) <= .16:
            return float(gap)
    return None


def lane_clear(grid, footprint, park):
    x, y, yaw = park
    c, s = math.cos(yaw), math.sin(yaw)
    probes = ([x+a*c-b*s, y+a*s+b*c, yaw+dyaw]
              for a, b, dyaw in product((-.15, 0., .12), (-.07, 0., .07), (-.09, 0., .09)))
    return (all(grid.covers_footprint(p, footprint) for p in probes) and
            blocked_segment(grid, [[x-LEAD_M*c, y-LEAD_M*s, yaw], park], footprint) is None)


def queue_options(coverage, reports, visits, index, headings, grid, footprint, max_gap):
    original = {r["site"]: r for r in coverage["rows"]}
    by_site, offers = defaultdict(list), defaultdict(list)
    for row in visits:
        by_site[row["site"]].append(row)
        if row["status"] == "captured_partial_route":
            offers[row["site"]].append((row["park"], "verified_partial_pick", 2))
    for report in reports:
        for row in report["results"]:
            if row["site"] not in original or row["tree"] != original[row["site"]]["tree"]:
                raise ValueError("Arm result from outside the original orchard inventory")
            for option in row["passing"]:
                if option["perturbations_passing"] > 0:
                    offers[row["site"]].append((option["park"], "arm_preflight", option["perturbations_passing"]))
    anchors = [r["arc_m"] for r in coverage["full_waypoints"]]
    results = []
    for site, row in original.items():
        past = by_site[site]
        done = any(p["status"] == "captured_full_route" for p in past)
        failed = [p["park"]["pose"] for p in past if p["status"] in FAILURES]
        options = {}
        if not done:
            for park, source, robust in offers[site]:
                pose, arc = park["pose"], park["arc_m"]
                gap = lane_gap(index, headings, pose)
                seen = sum(p["status"] == "captured_partial_route" and same_park(p["park"]["pose"], pose) for p in past)
                if (any(same_park(pose, old) for old in failed) or seen >= 3 or
                        arc <= LEAD_M+.35 or any(abs(arc-a) < LEAD_M+.35 for a in anchors) or
                        (source != "verified_partial_pick" and (gap is None or gap > max_gap)) or
                        not lane_clear(grid, footprint, pose)):
                    continue
                rank = (gap if gap is not None else max_gap) - .08*robust + .12*seen
                item = park | dict(evidence=source, support_gap_m=gap, robustness=robust, rank=float(rank))
                k = park_key(pose)
                if k not in options or options[k]["rank"] > rank:
                    options[k] = item
        ranked = sorted(options.values(), key=lambda r: (r["rank"], r["arc_m"]))[:4]
        status = ("captured_full_route" if done else "pending_qualified_park" if ranked else
                  "pending_requalification" if offers[site] or past else "pending_arm_evidence")
        results.append(dict(site=site, tree=row["tree"], status=status, parks=ranked,
                            visits=Counter(p["status"] for p in past)))
    if set(by_site) - original.keys():
        raise ValueError("A collection visit does not match an original orchard fruit")
    return results


def select_batch(book, size, spacing):
    sectors = defaultdict(list)
    for row in book:
        if row["parks"]:
            sectors[int(row["parks"][0]["arc_m"]//75)].append(row)
    chosen, used_trees = [], set()
    remaining = sorted(sectors)
    while remaining and len(chosen) < size:
        next_sectors = []
        for key in remaining:
            candidates = sorted(sectors[key], key=lambda r: (r["tree"] in used_trees, r["parks"][0]["rank"], r["site"]))
            for row in candidates:
                parks = [p for p in row["parks"] if all(abs(p["arc_m"]-q["arc_m"]) >= spacing
                         for selected in chosen for q in selected["parks"])]
                if not parks:
                    continue
                chosen.append(row | dict(parks=parks))
                used_trees.add(row["tree"])
                sectors[key].remove(row)
                if sectors[key]:
                    next_sectors.append(key)
                break
            if len(chosen) == size:
                break
        remaining = next_sectors
    return sorted(chosen, key=lambda r: r["parks"][0]["arc_m"])


def run(args):
    if (os.environ.get("ROS_DOMAIN_ID"), os.environ.get("ROS_LOCALHOST_ONLY")) != ("99", "1"):
        raise RuntimeError("The campaign coordinator must use the private orchard planning environment")
    fixed_file = args.campaign/"fixed_route.json"
    cover, route = read(args.coverage), read(fixed_file)
    sites = {r["site"] for r in cover["rows"]}
    if (cover["schema"] != COVERAGE or len(sites) != len(cover["rows"]) or
            [r["pose"] for r in cover["full_waypoints"]] != route["waypoints"] or len(route["waypoints"]) != 23):
        raise ValueError("Use the unchanged original orchard route and its full inventory")
    reports = [read(p) for p in args.arm]
    locked = cover["inputs"] | route["inputs"] | fingerprints([fixed_file, args.coverage, args.wood, Path(__file__), *args.arm])
    parking = []
    if args.fixed_parking_plugin:
        locked |= fingerprints([args.fixed_parking_plugin])
        parking = ["--fixed-parking-plugin", args.fixed_parking_plugin]
    for r in reports:
        if r["schema"] != ARM:
            raise ValueError("A native arm preflight is required")
        require_hashes(r["inputs"])
        locked |= r["inputs"]
    traces = []
    for reference in args.reference:
        proof, truth = reference/"verified_collection.json", reference/"nav_truth.jsonl"
        verified = read(proof)
        trace = read_trace(truth)
        if not verified["full_route"] or len(ordered_passages(trace, route["waypoints"])) != 23:
            raise ValueError("Lane guidance requires an actual complete original-route pass")
        traces.append(trace)
        locked |= verified["inputs"] | fingerprints([proof, truth])
    index, headings = lane_index(traces)
    map_ = Grid.read(Path(route["map"]))
    nav = Path(route["source"])/"rdk/nav2.yaml"
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    locked |= fingerprints([nav, map_.path, map_.image_path])
    visits, runs = [], list(dict.fromkeys(args.prior))
    for run_dir in runs:
        result, signed = audit_terminal(run_dir)
        visits.extend(result)
        locked |= signed
    require_hashes(locked)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output/"registration.json", dict(inputs=locked, prior=[str(r) for r in runs], inventory=len(sites),
         passes=args.passes, batch_size=args.batch_size, max_lane_gap_m=args.max_lane_gap,
         scope="Only sequential private Gazebo passes. Pending poses and plans do not count as harvests."))
    outcomes, ledger = [], None
    for number in range(1, args.passes+1):
        if shutil.disk_usage(args.output).free < MIN_FREE_BYTES:
            raise RuntimeError("Stop before exhausting the capture volume")
        work = args.output/f"pass_{number:03d}"
        work.mkdir()
        book = queue_options(cover, reports, visits, index, headings, map_, footprint, args.max_lane_gap)
        batch = select_batch(book, args.batch_size, args.min_spacing)
        roster = work/"queue.json"
        save(roster, dict(inputs=locked, original_fruit=book, selected=batch))
        if not batch:
            outcomes.append(dict(status="need_additional_requalification", queue=str(roster)))
            break
        patches = {b["site"]: b["parks"] for b in batch}
        rows = [r | dict(parks=patches[r["site"]]) if r["site"] in patches else r for r in cover["rows"]]
        candidate = work/"coverage.json"
        save(candidate, cover | dict(rows=rows, inputs=locked | fingerprints([roster])))
        plan, aligned = work/"plan", work/"aligned"
        command = [part for name in patches for part in ("--site", name)]
        result = isolated_command("full_orchard_batch_queue", 99, ["--campaign", args.campaign, "--coverage", candidate,
                                   "--output", plan, "--budget", 48, *command])
        if not result.returncode:
            prep = [part for name in patches for part in ("--lead-in", name, LEAD_M)]
            result = isolated_command("full_orchard_aligned_plan", 99, ["--campaign", args.campaign,
                        "--source", plan/"capture_pass.json", "--output", aligned, *prep])
        if result.returncode or args.plan_only:
            outcome = dict(status="planning_veto" if result.returncode else "ready_plan_only", sites=list(patches),
                           returncode=result.returncode)
            save(work/"outcome.json", outcome)
            outcomes.append(outcome)
            break
        capture = work/"capture"
        result = isolated_command("full_orchard_collect", 94, ["--plan", aligned/"capture_pass.json", "--wood", args.wood,
                     "--output", capture, "--simulation-tracking", "--simulation-unloading", "--simulation-review-parks",
                     *parking])
        try:
            new_visits, signed = audit_terminal(capture)
        except (FileNotFoundError, ValueError) as error:
            outcome = dict(status="capture_not_auditable", returncode=result.returncode, error=str(error))
            save(work/"outcome.json", outcome)
            outcomes.append(outcome)
            break
        locked |= signed
        visits.extend(new_visits)
        runs.append(capture)
        ledger = work/"ledger.json"
        build(args.coverage, runs, ledger)
        outcome = dict(status="pass_stopped" if result.returncode else "pass_complete",
                       sites=list(patches), visits=new_visits, capture=str(capture), ledger=str(ledger))
        save(work/"outcome.json", outcome)
        outcomes.append(outcome)
        print(json.dumps(outcome), flush=True)
    save(args.output/"campaign_receipt.json", dict(ledger=str(ledger) if ledger else None,
         runs=[str(r) for r in runs], outcomes=outcomes))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda s: Path(s).resolve()
    for name in ("campaign", "coverage", "wood", "output"):
        p.add_argument("--"+name, required=True, type=path)
    p.add_argument("--arm", type=path, required=True, action="append")
    p.add_argument("--reference", type=path, required=True, action="append")
    p.add_argument("--prior", type=path, action="append", default=[])
    p.add_argument("--fixed-parking-plugin", type=path)
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=5)
    p.add_argument("--max-lane-gap", type=float, default=.40)
    p.add_argument("--min-spacing", type=float, default=8.)
    p.add_argument("--plan-only", action="store_true")
    args = p.parse_args()
    if not (1 <= args.passes <= 12 and 1 <= args.batch_size <= MAX_BATCH_WITH_UNLOAD and
            .05 <= args.max_lane_gap <= .8 and 3. <= args.min_spacing <= 35.):
        p.error("Require bounded pass count, batch size, station spacing and same-lane gap")
    run(args)
