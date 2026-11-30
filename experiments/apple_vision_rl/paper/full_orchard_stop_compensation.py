"""Requalify nominal arm poses after compensating a measured vehicle stop shortfall."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import ordered_passages, read_trace
from .full_orchard_coverage import SCHEMA as COVERAGE
from .full_orchard_dataset import SCHEMA as LEDGER
from .full_orchard_grouped_parks import passing_perturbations
from .full_orchard_park_atlas import park_key, shortlist
from .full_orchard_rolling_campaign import LEAD_M, lane_clear, lane_gap, lane_index, same_park
from .full_orchard_teacher_hints import arm_reports, arrival_sign, past_evidence
from .joint_stations import read, save
from .mobile_map import Grid


SCHEMA = "stock-orchard-measured-stop-compensation-v1"


def translated_goal(pose, median):
    x, y, yaw = pose
    return [x-median*math.cos(yaw), y-median*math.sin(yaw), yaw]


def candidates(reports, pending, bias, support):
    already_robust, tested = set(), defaultdict(set)
    for report in reports:
        for row in report["results"]:
            site = row["site"]
            tested[site].update(park_key(r["park"]["pose"]) for r in row["parks"])
            if any(bias["perturbation"] in passing_perturbations(p) for p in row["passing"]):
                already_robust.add(site)
    chosen = defaultdict(list)
    for report in reports:
        for row in report["results"]:
            site = row["site"]
            if site not in pending or site in already_robust:
                continue
            for prior in row["passing"]:
                old = prior["park"]
                pose = translated_goal(old["pose"], bias["median_m"])
                if (park_key(pose) in tested[site] or
                        any(same_park(pose, v["pose"]) for v in chosen[site])):
                    continue
                gap = support(old["arc_m"], pose, abs(bias["median_m"]))
                if gap is not None:
                    chosen[site].append(old | dict(pose=pose, nominal_arm_park=old["pose"], advance_m=-bias["median_m"],
                          measurement_gap_m=gap, rank_cost=old.get("rank_cost", .2)+gap, family=SCHEMA))
    return {site: sorted(offers, key=lambda r: r["rank_cost"])[:3] for site, offers in chosen.items() if offers}


def run(args):
    source, data = read(args.coverage), read(args.ledger)
    fixed = args.campaign/"fixed_route.json"
    route = read(fixed)
    names = {r["site"]: r["tree"] for r in source["rows"]}
    anchors = source["full_waypoints"]
    if ((source["schema"], data["schema"]) != (COVERAGE, LEDGER) or len(anchors) != 23 or
            [r["pose"] for r in anchors] != route["waypoints"] or names != {s:r["tree"] for s,r in data["sites"].items()}):
        raise ValueError("Use the original mapped orchard and all twenty-three fixed points")
    trace_file, proof = args.reference/"nav_truth.jsonl", args.reference/"verified_collection.json"
    trace, proof_data = read_trace(trace_file), read(proof)
    if not proof_data["full_route"] or len(ordered_passages(trace, route["waypoints"])) != 23:
        raise ValueError("Do not extrapolate vehicle parking from an incomplete route")
    visits, observations, actual = past_evidence(args.run, args.calibrate_run)
    bias = arrival_sign(observations)
    if not -.14 <= bias["median_m"] <= -.025:
        raise ValueError("This proposal only addresses the measured modest stopping shortfall")
    reports, arm = arm_reports(args.arm)
    if any(names.get(r["site"]) != r["tree"] for report in reports for r in report["results"]):
        raise ValueError("Native preflight must refer to the same original fruit identities")
    grid = Grid.read(Path(route["map"]))
    nav = Path(route["source"])/"rdk/nav2.yaml"
    inputs = source["inputs"] | data["inputs"] | route["inputs"] | proof_data["inputs"] | actual | arm | fingerprints(
        [args.coverage, args.ledger, fixed, trace_file, proof, grid.path, grid.image_path, nav, Path(__file__)])
    require_hashes(inputs)
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    index, headings = lane_index([trace])
    station = [r["arc_m"] for r in anchors]

    def support(arc, pose, shift):
        span = LEAD_M+.35+shift
        if arc <= span or any(abs(arc-a) <= span for a in station):
            return None
        gap = lane_gap(index, headings, pose)
        return gap if gap is not None and gap <= .35 and lane_clear(grid, footprint, pose) else None

    tried = {r["site"] for r in visits if r["status"] != "not_attempted"}
    pending = {site for site,row in data["sites"].items() if not row["full_route"]} - tried - set(args.exclude)
    new = candidates(reports, pending, bias, support)
    proposals = [dict(site=s, tree=names[s], status="untested_candidate_poses", atlas_parks=opts,
                 sector=int(opts[0]["arc_m"]//30), prior_arm_tested_poses=1) for s,opts in new.items()]
    selected = shortlist(proposals, args.limit)
    args.output.mkdir(parents=True, exist_ok=False)
    record = args.output/"offset_proposals.json"
    save(record, dict(schema=SCHEMA, inputs=inputs, sites=selected, bias=bias, all_candidates=new,
                      scope="Shift the requested goal, not the fruit or the stopped pose witness; "
                      "new MoveIt and live checks required."))
    rows = [r | dict(parks=new[r["site"]]) if r["site"] in selected else r for r in source["rows"]]
    save(args.output/"coverage.json", source | dict(rows=rows, inputs=inputs | fingerprints([record])))
    print(json.dumps(dict(proposed=len(selected), geometry_candidates=len(new), bias=bias)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda value: Path(value).resolve()
    for key in ("campaign", "coverage", "ledger", "reference", "output"):
        p.add_argument("--"+key, type=path, required=True)
    for key in ("arm", "run", "calibrate-run"):
        p.add_argument("--"+key, type=path, action="append", required=True)
    p.add_argument("--exclude", action="append", default=[])
    p.add_argument("--limit", type=int, default=30)
    args = p.parse_args()
    if not 1 <= args.limit <= 60:
        p.error("Use a bounded stop-offset screening batch")
    run(args)
