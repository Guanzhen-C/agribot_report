"""Index actual route captures separately from finite tool and arm checks."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .full_orchard_arm_preflight import SCHEMA as ARM
from .full_orchard_axial_capture import DEPTH_SCHEMA
from .full_orchard_batch_receipt import dataset_paths
from .full_orchard_grouped_parks import passing_perturbations
from .joint_stations import read, save
from .orchard_tool_clearance import SCHEMA as TOOL


def inventory(campaign, receipt, atlas, depth_books, output):
    original, fixed = campaign/"route_fruit_inventory.json", campaign/"fixed_route.json"
    stock, route, snap, static = map(read, (original, fixed, receipt, atlas))
    ledger = Path(snap["ledger"])
    data = read(ledger)
    paths = dataset_paths(data)
    ids = lambda rows: {row["site"]:(row["tree"],row["socket_pose"]) for row in rows}
    fruit = ids(stock["rows"])
    if (len(fruit)!=len(stock["rows"]) or len(route["waypoints"])!=23 or
            [p["pose"] for p in stock["anchors"]]!=route["waypoints"] or static["schema"]!=TOOL or
            static["world_source"]!=route["source"] or ids(static["records"])!=fruit or data["sites"].keys()!=fruit.keys()):
        raise ValueError("Use the full original orchard, poses, and route")
    inputs = fingerprints([original, fixed, receipt, atlas, ledger, Path(__file__)])
    for report in (stock,route,snap,static,data):
        inputs |= report["inputs"]
    require_hashes(inputs)
    native,depths = defaultdict(list),defaultdict(list)
    skipped=[]
    included=[]
    for file in sorted(campaign.rglob("arm_preflight.json")):
        try:
            report=read(file)
            require_hashes(report["inputs"])
            if report["schema"]!=ARM or any(row["tree"]!=fruit[row["site"]][0] for row in report["results"]):
                raise ValueError("Incorrect original fruit or native schema")
        except (KeyError,ValueError,OSError) as error:
            skipped.append(dict(receipt=str(file),reason=str(error)))
            continue
        included.append(file)
        for row in report["results"]:
            if row["parks"]:
                native[row["site"]].append(dict(receipt=str(file),parks=len(row["parks"]),
                      sufficiently_checked=[p["park"]["pose"] for p in row["passing"]],
                      side_checked=[p["park"]["pose"] for p in row["passing"] if 0 in passing_perturbations(p)]))
    for file in depth_books:
        report=read(file)
        if (report["schema"]!=DEPTH_SCHEMA or report["fixed_waypoints"]!=route["waypoints"] or report["source"]!=route["source"]):
            raise ValueError("The certified stem position is not for this original orchard and route")
        require_hashes(report["inputs"])
        included.append(file)
        for site,row in report["ready"].items():
            if row["tree"]!=fruit[site][0]:
                raise ValueError("The stem position references the wrong original tree")
            depths[site].append(dict(receipt=str(file),pose=row["park"]["pose"],depth_m=row["depth_m"]))
    tool={r["site"]:r for r in static["records"]}
    records=[]
    for site,row in sorted(data["sites"].items()):
        samples=row["full_route"]
        std=native.get(site,[])
        alternate=depths.get(site,[])
        if samples:
            state="verified_complete_route_pick"
        elif alternate or any(p["sufficiently_checked"] for p in std):
            state="native_chain_only"
        elif std:
            state="native_tested_no_chain"
        else:
            state="no_native_case_yet"
        records.append(dict(site=site,tree=row["tree"],state=state,complete_demos=[r["path"] for r in samples],
                    partial_demos=[r["path"] for r in row["partial"]],standard_arm=std,axial_arm=alternate,
                    took=minimal_trial(tool[site])))
    info=dict(inventory=len(records),complete_demos=len(paths),labeled_actions=sum(n for _,n in paths.values()),
               states=Counter(r["state"] for r in records),with_static_choice=sum(r["took"]["clear"]>0 for r in records),
               native_and_axial_receipts=len(included),excluded_receipts=len(skipped))
    inputs|=fingerprints(included)
    require_hashes(inputs)
    save(output,dict(inputs=inputs,summary=info,rows=records,excluded=skipped,
                     scope="Finite stock tests. Missing paths or tool samples are unresolved, not proof of unpickability."))
    print(json.dumps(info),flush=True)


def minimal_trial(row):
    return dict(tested=row["tested"],clear=len(row["candidates"]))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    path=lambda value:Path(value).resolve()
    for field in ("campaign","receipt","atlas","output"):
        p.add_argument("--"+field,type=path,required=True)
    p.add_argument("--depth-book",type=path,action="append",default=[])
    a=p.parse_args()
    inventory(a.campaign,a.receipt,a.atlas,a.depth_book,a.output)
