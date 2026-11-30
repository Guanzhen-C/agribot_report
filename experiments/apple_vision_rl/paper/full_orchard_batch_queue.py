"""Qualify multi-fruit software capture passes with the original Smac planner."""

import argparse
from contextlib import contextmanager
import heapq
import json
import math
import os
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import MAX_BATCH_WITH_UNLOAD, UNLOAD_MODE
from .full_orchard_coverage import SCHEMA as COVERAGE
from .full_orchard_pass_queue import path_check
from .full_orchard_route import ordered_legs
from .joint_stations import read, save
from .mobile_map import Grid
from .orchard_smac_preflight import DOMAIN, planner


SCHEMA = "stock-23-waypoint-multi-fruit-pass-v1"


def shortlist(rows, exclude, count):
    """Spread the first batch over different trees, then revisit trees in future batches."""
    candidates = sorted((r for r in rows if r["parks"] and r["site"] not in exclude),
                        key=lambda r: (r["parks"][0]["arc_m"], r["site"]))
    by_tree = {}
    for r in candidates:
        by_tree.setdefault(r["tree"], r)
    unique = list(by_tree.values())
    if len(unique) > count:
        selected = [unique[(len(unique)*i + len(unique)//2)//count]["site"] for i in range(count)]
    else:
        selected = [r["site"] for r in unique]
        seen = set(selected)
        selected += [r["site"] for r in candidates if r["site"] not in seen][:count-len(selected)]
    return selected


def park_alternatives(options, limit):
    """Yield the cheapest ranked alternatives without constructing the Cartesian product."""
    zero = (0,)*len(options)
    pending, seen = [(0, zero)], {zero}
    for _ in range(limit):
        if not pending:
            return
        _, order = heapq.heappop(pending)
        yield order
        for i,(rank,parks) in enumerate(zip(order,options,strict=True)):
            if rank+1 == len(parks):
                continue
            following = (*order[:i],rank+1,*order[i+1:])
            if following not in seen:
                seen.add(following)
                heapq.heappush(pending,(sum(following),following))


def group_parks(sites, options, order):
    selected = sorted((opts[i]|dict(sites=[s]) for s,opts,i in zip(sites,options,order,strict=True)),
                      key=lambda park:park["arc_m"])
    grouped = []
    for stop in selected:
        if grouped and stop["arc_m"] == grouped[-1]["arc_m"]:
            if stop["pose"] != grouped[-1]["pose"]:
                raise ValueError("Different parking poses at the same route station")
            grouped[-1]["sites"].extend(stop["sites"])
            continue
        if (grouped and math.dist(stop["pose"][:2],grouped[-1]["pose"][:2]) < .25 and
                stop["arc_m"]-grouped[-1]["arc_m"] < .60):
            raise ValueError("Individually recorded stops must allow measurable drive travel")
        grouped.append(stop)
    return grouped


def qualify(campaign, coverage, out, sites, excluded, count, budget):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY")) != (DOMAIN,"1"):
        raise RuntimeError("Use the local planning-only ROS domain")
    fixed_file, config = campaign/"fixed_route.json", campaign/"nav2_planning.yaml"
    source, route = read(coverage), read(fixed_file)
    require_hashes(source["inputs"]|route["inputs"])
    order = list(range(1,24))
    if (source["schema"] != COVERAGE or [a["waypoint"] for a in source["full_waypoints"]] != order or
            [a["pose"] for a in source["full_waypoints"]] != route["waypoints"]):
        raise ValueError("Candidate stops must belong to the exact original 23-point route")
    by_site = {r["site"]:r for r in source["rows"]}
    if not 1 <= count <= MAX_BATCH_WITH_UNLOAD or budget < 1:
        raise ValueError("Use a positive search budget and bounded simulated cargo batch")
    sites = sites or shortlist(source["rows"], set(excluded), count)
    if (not 1 <= len(set(sites)) == len(sites) <= MAX_BATCH_WITH_UNLOAD or set(sites)&set(excluded) or
            any(s not in by_site or not by_site[s]["parks"] for s in sites)):
        raise ValueError("Use distinct registered original fruit with candidate parks")
    options = [by_site[s]["parks"] for s in sites]
    trials = list(park_alternatives(options,budget))
    out.mkdir(parents=True,exist_ok=False)
    registration = out/"assignments.json"
    inputs = source["inputs"]|route["inputs"]|fingerprints([coverage,fixed_file,config,Path(__file__)])
    save(registration,dict(schema=SCHEMA,inputs=inputs,sites=sites,excluded=excluded,option_indices=trials,
                           scope="Native planning only; no driven route or positive grasp claim."))
    receipts, cached, admitted = [], {}, None
    grid = Grid.read(Path(route["map"]))
    with contextmanager(planner)(grid,config,route["pose"],out) as query:
        for ranks in trials:
            try:
                legs = ordered_legs(source["full_waypoints"],group_parks(sites,options,ranks))
            except ValueError as error:
                receipts.append(dict(option=ranks,status="order_veto",error=str(error)))
                continue
            start, checks = route["pose"], []
            for leg in legs:
                goals = leg["goals"]
                key = tuple(start),tuple(map(tuple,goals))
                if key not in cached:
                    path,status,elapsed = query(start,goals)
                    cached[key] = dict(start=start,goals=goals,status=status,path=path,planning_wall_s=elapsed,
                                       **path_check(path,status,goals))
                check = cached[key]
                checks.append(check)
                if not check["accepted"]:
                    break
                start = goals[-1]
            ok = len(checks) == len(legs) and all(c["accepted"] for c in checks)
            receipts.append(dict(option=ranks,legs=legs,checked=checks,status="admitted" if ok else "planner_veto"))
            if ok:
                admitted = legs
                break
    proof = out/"planning_results.json"
    save(proof,dict(schema=SCHEMA,inputs=fingerprints([registration]),trials=receipts,admitted=admitted is not None))
    if admitted:
        save(out/"capture_pass.json",dict(schema=SCHEMA,source=route["source"],full_map=route["map"],start=route["pose"],
             fixed_waypoints=route["waypoints"],pass_order=order,legs=admitted,local_only=True,unload_mode=UNLOAD_MODE,
             inputs=inputs|fingerprints([registration,proof]),scope="Original orchard physical teacher; software unloading only."))
    print(json.dumps(dict(sites=sites,trials=len(receipts),admitted=admitted is not None)),flush=True)
    return admitted is not None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("campaign","coverage","output"):
        parser.add_argument("--"+arg,type=lambda s:Path(s).resolve(),required=True)
    parser.add_argument("--site",action="append",default=[])
    parser.add_argument("--exclude",action="append",default=[])
    parser.add_argument("--count",type=int,default=8)
    parser.add_argument("--budget",type=int,default=36)
    args = parser.parse_args()
    if not qualify(args.campaign,args.coverage,args.output,args.site,args.exclude,args.count,args.budget):
        raise SystemExit(1)
