"""Freeze a capacity-limited next harvest pass and check every leg with native Smac."""

import argparse
from contextlib import contextmanager
from itertools import product
import json
import math
import os
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .full_orchard_coverage import SCHEMA as COVERAGE
from .full_orchard_route import ordered_legs
from .joint_stations import read, save
from .mobile_map import Grid
from .orchard_smac_preflight import planner


SCHEMA = "stock-23-waypoint-capacity-limited-pass-v1"


def shortlist(rows, done, count):
    remaining = sorted((row for row in rows if row["parks"] and row["site"] not in done),
                       key=lambda row:(row["parks"][0]["arc_m"],row["site"]))
    picked, seen = [], set()
    for row in remaining:
        if row["tree"] not in seen:
            seen.add(row["tree"])
            picked.append(row["site"])
        if len(picked)==count:
            break
    return picked


def path_check(path, status, goals):
    cursor, distances = 0, []
    for goal in goals:
        if cursor>=len(path):
            break
        at = min(range(cursor,len(path)),key=lambda i:math.dist(path[i][:2],goal[:2]))
        distances.append(math.dist(path[at][:2],goal[:2]))
        cursor = at+1
    yaw = abs(math.remainder(path[-1][2]-goals[-1][2],math.tau)) if path else None
    return dict(accepted=status=="succeeded" and len(distances)==len(goals) and max(distances)<=.20 and yaw<=.15,
                route_errors_m=distances,terminal_yaw_error_rad=yaw)


def qualify(campaign, coverage, out, sites, exclude, budget):
    if (os.environ.get("ROS_DOMAIN_ID"),os.environ.get("ROS_LOCALHOST_ONLY"))!=("99","1"):
        raise RuntimeError("Use the local planning-only domain 99; do not send drive commands")
    fixed_file, config = campaign/"fixed_route.json",campaign/"nav2_planning.yaml"
    source, plan = read(coverage),read(fixed_file)
    require_hashes(source["inputs"]|plan["inputs"])
    if source["schema"]!=COVERAGE or len(source["full_waypoints"])!=23:
        raise ValueError("Only the complete stock orchard route may supply a new pass")
    by_site = {r["site"]:r for r in source["rows"]}
    sites = sites or shortlist(source["rows"],set(exclude),3)
    if (not 1<=len(set(sites))==len(sites)<=3 or set(sites)&set(exclude) or
            any(not by_site[s]["parks"] for s in sites) or budget<=0):
        raise ValueError("Require one to three new, original candidate apples")
    # Park alternatives were scored before any arm or controller result. Retain every failed query.
    options = [by_site[s]["parks"] for s in sites]
    choices = sorted(product(*(range(len(row)) for row in options)),key=lambda ids:(sum(ids),ids))[:budget]
    out.mkdir(parents=True,exist_ok=False)
    registration = out/"assignments.json"
    inputs = source["inputs"]|plan["inputs"]|fingerprints([coverage,fixed_file,config,Path(__file__)])
    save(registration,dict(schema=SCHEMA,inputs=inputs,sites=sites,exclude=exclude,option_indices=choices,
                           scope="Only native planner qualification; no drive, grasp or training label."))
    receipts, admitted = [], None
    grid = Grid.read(Path(plan["map"]))
    with contextmanager(planner)(grid,config,plan["pose"],out) as query:
        for pair in choices:
            raw = [opts[i]|dict(sites=[s]) for opts,i,s in zip(options,pair,sites,strict=True)]
            parks = sorted(raw,key=lambda r:r["arc_m"])
            try:
                legs = ordered_legs(source["full_waypoints"],parks)
            except ValueError as error:
                receipts.append(dict(option=list(pair),status="order_veto",error=str(error)))
                continue
            checked, start = [],plan["pose"]
            for leg in legs:
                path,status,elapsed = query(start,leg["goals"])
                measured = path_check(path,status,leg["goals"])
                checked.append(dict(start=start,status=status,path=path,planning_wall_s=elapsed,**measured))
                if not measured["accepted"]:
                    break
                start = leg["goals"][-1]
            ok = len(checked)==len(legs) and all(r["accepted"] for r in checked)
            receipts.append(dict(option=list(pair),legs=legs,checked=checked,status="admitted" if ok else "planner_veto"))
            if ok:
                admitted = legs
                break
    proof = out/"planning_results.json"
    save(proof,dict(schema=SCHEMA,inputs=fingerprints([registration]),trials=receipts,admitted=admitted is not None))
    if admitted:
        save(out/"capture_pass.json",dict(schema=SCHEMA,source=plan["source"],full_map=plan["map"],start=plan["pose"],
             fixed_waypoints=plan["waypoints"],pass_order=list(range(1,24)),legs=admitted,local_only=True,
             inputs=inputs|fingerprints([registration,proof]),scope="Original orchard next physical teacher pass"))
    print(json.dumps(dict(sites=sites,trials=len(receipts),admitted=bool(admitted))),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("campaign","coverage","output"):
        p.add_argument("--"+arg,type=lambda s:Path(s).resolve(),required=True)
    p.add_argument("--site",action="append",default=[])
    p.add_argument("--exclude",action="append",default=[])
    p.add_argument("--budget",type=int,default=12)
    a = p.parse_args()
    qualify(a.campaign,a.coverage,a.output,a.site,a.exclude,a.budget)
