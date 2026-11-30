"""Qualify several original apples at one exact measured-lane parking goal."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
import math
from pathlib import Path

import yaml

from .approach_capture import fingerprints, require_hashes
from .full_orchard_arm_preflight import PERTURBATIONS, SCHEMA as ARM
from .full_orchard_collect import MAX_BATCH_WITH_UNLOAD, ordered_passages, read_trace
from .full_orchard_coverage import SCHEMA as COVERAGE
from .full_orchard_dataset import SCHEMA as LEDGER
from .full_orchard_park_atlas import SCHEMA as ATLAS
from .full_orchard_rolling_campaign import (FAILURES, LEAD_M, audit_terminal, lane_clear, lane_gap,
                                          lane_index, same_park)
from .joint_stations import read, save
from .mobile_map import Grid


SCHEMA = "original-route-shared-parking-v1"


def station_key(park):
    x, y, yaw = map(float, park["pose"])
    values = float(park["arc_m"]), x, y, yaw
    if not all(map(math.isfinite, values)):
        raise ValueError("Parking stations must have finite original coordinates")
    return values


def passing_perturbations(row):
    if row.get("state") != "complete_chain_found":
        return set()
    checks = row.get("perturbations", [])
    if len(checks) != len(PERTURBATIONS):
        return set()
    return {i for i, check in enumerate(checks) if check["labels"] == [1, 1, 1, 1]}


def shared_options(atlas, prior, pending, support):
    tested, exact = {}, defaultdict(dict)
    for report in prior:
        for row in report["results"]:
            if row["site"] in pending:
                for result in row["parks"]:
                    park = result["park"]
                    key = row["site"], station_key(park)
                    tested[key] = tested.get(key, set()) | passing_perturbations(result)
                    if tested[key]:
                        exact[key[1]][key[0]] = park
    for row in atlas["sites"]:
        if row["site"] in pending:
            for park in row["atlas_parks"]:
                key = station_key(park)
                if (row["site"], key) not in tested:
                    exact[key][row["site"]] = park

    grouped = defaultdict(list)
    for key, members in exact.items():
        if len(members) < 2:
            continue
        representative = next(iter(members.values()))
        clearance = support(representative)
        if clearance is None:
            continue
        for size in (2, 3):
            for sites in combinations(sorted(members), size):
                known = [s for s in sites if tested.get((s, key))]
                rank = [-len(known), -len(sites), clearance,
                        sum(members[s].get("rank_cost", .25) for s in sites)/size, key[0]]
                grouped[sites].append(dict(park=representative, known_individual_plans=known,
                                           same_lane_gap_m=clearance, rank=rank))

    offers = []
    for sites, choices in grouped.items():
        distinct = []
        for choice in sorted(choices, key=lambda r: r["rank"]):
            if all(not same_park(choice["park"]["pose"], c["park"]["pose"]) for c in distinct):
                distinct.append(choice)
                if len(distinct) == 2:
                    break
        offers.append(dict(sites=list(sites), choices=distinct))
    return offers


def round_robin(groups, site_limit):
    sectors = defaultdict(list)
    for row in groups:
        sectors[int(row["choices"][0]["park"]["arc_m"]//75)].append(row)
    for rows in sectors.values():
        rows.sort(key=lambda group: (group["choices"][0]["rank"], group["sites"]))
    selected, used = [], set()
    for items in round_interleave(sectors):
        sites = set(items["sites"])
        if not used & sites and len(used)+len(sites) <= site_limit:
            selected.append(items)
            used |= sites
    return selected


def round_interleave(sectors):
    rows = [iter(sectors[key]) for key in sorted(sectors)]
    while rows:
        active = []
        for group in rows:
            row = next(group, None)
            if row is not None:
                yield row
                active.append(group)
        rows = active


def certify_groups(groups, arm, blocked, pending, site_limit, spacing):
    evidence = {row["site"]: {station_key(p["park"]): passing_perturbations(p) for p in row["passing"]}
                for row in arm["results"]}
    ready = []
    for group in groups:
        for candidate in group["choices"]:
            park = candidate["park"]
            key = station_key(park)
            viable = {s: evidence.get(s, {}).get(key, set()) for s in group["sites"] if s in pending and
                      not any(same_park(park["pose"], old) for old in blocked.get(s, ()))}
            for size in (3, 2):
                for sites in combinations(viable, size):
                    common = set.intersection(*(viable[s] for s in sites))
                    if common:
                        ready.append(dict(sites=list(sites), park=park, common_perturbations=sorted(common),
                                          gap_m=candidate["same_lane_gap_m"]))
    selected, used = [], set()
    ranked = sorted(ready, key=lambda r: (-len(r["sites"]), -len(r["common_perturbations"]), r["gap_m"]))
    for row in ranked:
        sites = set(row["sites"])
        if (len(sites|used) <= site_limit and not sites & used and
                all(abs(row["park"]["arc_m"]-r["park"]["arc_m"]) >= spacing for r in selected)):
            selected.append(row)
            used |= sites
    return ready, sorted(selected, key=lambda r: r["park"]["arc_m"])


def propose(args):
    atlas, cover, data = map(read, (args.atlas, args.coverage, args.ledger))
    fixed, truth, proof = (args.campaign/"fixed_route.json", args.reference/"nav_truth.jsonl",
                           args.reference/"verified_collection.json")
    route, observed = read(fixed), read(proof)
    ids = {r["site"]: r["tree"] for r in cover["rows"]}
    trace = read_trace(truth)
    if ((atlas["schema"], cover["schema"], data["schema"]) != (ATLAS, COVERAGE, LEDGER) or
            ids != {r["site"]: r["tree"] for r in atlas["sites"]} or ids != {s: r["tree"] for s, r in data["sites"].items()} or
            len(ids) != len(cover["rows"]) or len(route["waypoints"]) != 23 or not observed["full_route"] or
            [r["pose"] for r in cover["full_waypoints"]] != route["waypoints"] or
            len(ordered_passages(trace, route["waypoints"])) != 23):
        raise ValueError("The measured reference, parking atlas, and ledger must use the same complete original route")
    reports, locked = [], atlas["inputs"] | cover["inputs"] | data["inputs"] | observed["inputs"] | route["inputs"]
    for path in args.arm_prior:
        report = read(path)
        if report["schema"] != ARM or any(ids.get(r["site"]) != r["tree"] for r in report["results"]):
            raise ValueError("Arm evidence must describe the original registered inventory")
        reports.append(report)
        locked |= report["inputs"]
    nav = Path(route["source"])/"rdk/nav2.yaml"
    grid = Grid.read(Path(route["map"]))
    validate_input = [args.atlas, args.coverage, args.ledger, fixed, proof, truth, nav, grid.path,
                      grid.image_path, Path(__file__), *args.arm_prior]
    locked |= fingerprints(validate_input)
    require_hashes(locked)
    footprint = json.loads(yaml.safe_load(nav.read_text())["global_costmap"]["global_costmap"]["ros__parameters"]["footprint"])
    lane, headings = lane_index([trace])
    anchors = [r["arc_m"] for r in cover["full_waypoints"]]

    def support(park):
        station, *pose = station_key(park)
        if station <= LEAD_M+.35 or any(abs(a-station) <= LEAD_M+.35 for a in anchors):
            return None
        gap = lane_gap(lane, headings, pose)
        return gap if gap is not None and gap <= args.max_lane_gap and lane_clear(grid, footprint, pose) else None

    pending = {s for s, row in data["sites"].items() if not row["full_route"]} - set(args.exclude)
    groups = shared_options(atlas, reports, pending, support)
    selected = round_robin(groups, args.site_limit)
    options = {site: [r["park"] for r in group["choices"]] for group in selected for site in group["sites"]}
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    proof_path = root/"shared_proposals.json"
    save(proof_path, dict(schema=SCHEMA, inputs=locked, groups=selected, sites=list(options),
                          possible_group_count=len(groups), proposed_sites=len(options),
                          scope="Geometric common parks only; each fruit needs another native loaded-arm check."))
    rows = [r | dict(parks=options[r["site"]]) if r["site"] in options else r for r in cover["rows"]]
    save(root/"coverage.json", cover | dict(rows=rows, inputs=locked | fingerprints([proof_path])))
    print(json.dumps(dict(geometry_groups=len(groups), proposed_groups=len(selected), proposed_sites=len(options))), flush=True)


def admit(args):
    proposal_path, coverage_path = args.proposal/"shared_proposals.json", args.proposal/"coverage.json"
    proposal, cover, arm, ledger = map(read, (proposal_path, coverage_path, args.arm, args.ledger))
    if ((proposal["schema"], cover["schema"], arm["schema"], ledger["schema"]) != (SCHEMA, COVERAGE, ARM, LEDGER) or
            any(arm["inputs"].get(k) != v for k, v in fingerprints([coverage_path, proposal_path]).items()) or
            set(proposal["sites"]) != {r["site"] for r in arm["results"]} or
            not set(proposal["sites"]) <= set(arm["actor_sites"])):
        raise ValueError("Use the native group-aware preflight for exactly the registered coverage")
    signed = cover["inputs"] | arm["inputs"] | ledger["inputs"] | fingerprints(
        [proposal_path, coverage_path, args.arm, args.ledger, Path(__file__)])
    blocked = defaultdict(list)
    for folder in args.run:
        visits, audit = audit_terminal(folder)
        signed |= audit
        for visit in visits:
            if visit["status"] in FAILURES:
                blocked[visit["site"]].append(visit["park"]["pose"])
    require_hashes(signed)
    pending = {s for s, row in ledger["sites"].items() if not row["full_route"]}
    ready, selected = certify_groups(proposal["groups"], arm, blocked, pending, args.site_limit, args.min_spacing)
    pins = {site: [g["park"]] for g in selected for site in g["sites"]}
    args.output.mkdir(parents=True, exist_ok=False)
    proof = args.output/"shared_admission.json"
    save(proof, dict(schema=SCHEMA, inputs=signed, sites=list(pins), ready=ready, selected=selected,
                    scope="Matching nominal and perturbation arm checks; no simulation motion or grasp credited."))
    rows = [r | dict(parks=pins[r["site"]]) if r["site"] in pins else r for r in cover["rows"]]
    save(args.output/"coverage.json", cover | dict(rows=rows, inputs=signed | fingerprints([proof])))
    print(json.dumps(dict(verified_arm_groups=len(ready), selected_groups=len(selected), sites=list(pins))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    proposed = commands.add_parser("propose")
    admitted = commands.add_parser("admit")
    path = lambda s: Path(s).resolve()
    for cmd, names in ((proposed, ("campaign", "atlas", "coverage", "ledger", "reference", "output")),
                       (admitted, ("proposal", "arm", "ledger", "output"))):
        for name in names:
            cmd.add_argument("--"+name, required=True, type=path)
    proposed.add_argument("--site-limit", type=int, default=56)
    proposed.add_argument("--max-lane-gap", type=float, default=.32)
    proposed.add_argument("--arm-prior", type=path, action="append", default=[])
    proposed.add_argument("--exclude", action="append", default=[])
    admitted.add_argument("--site-limit", type=int, default=16)
    admitted.add_argument("--min-spacing", type=float, default=8.)
    admitted.add_argument("--run", type=path, action="append", default=[])
    args = parser.parse_args()
    if args.command == "propose":
        if not (2 <= args.site_limit <= 180 and .05 <= args.max_lane_gap <= .5):
            parser.error("Use bounded screening and lane gap")
        propose(args)
    else:
        if not (2 <= args.site_limit <= MAX_BATCH_WITH_UNLOAD and 3. <= args.min_spacing <= 30.):
            parser.error("Use a bounded fruit batch and station spacing")
        admit(args)
