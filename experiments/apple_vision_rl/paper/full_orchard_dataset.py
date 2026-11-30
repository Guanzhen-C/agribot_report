"""Keep verified full-route samples distinct from parked and interrupted attempts."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from . import collect
from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import SCHEMA as CAPTURE, ordered_passages, read_trace
from .full_orchard_coverage import SCHEMA as COVERAGE
from .joint_stations import read, save


SCHEMA = "original-orchard-motion-capture-dataset-v1"


def audit_pick(run, receipt, mission, trace):
    site = receipt["site"]
    folder = run/"episodes"/site
    report = folder/"accepted.json"
    if read(report) != receipt:
        raise ValueError("Mission receipt does not match the unchanged fruit recording")
    require_hashes(receipt["inputs"])
    check = collect.verified_episode(folder, site, 0)
    if check["data"]!=receipt["data"]:
        raise ValueError("Training sample path is not owned by this driving trial")
    motion = receipt["drive"]
    lo,hi = motion["sim_window"]
    observed = [r for r in trace if lo<r["sim_time_sec"]<=hi]
    if not observed or not any(r["permitted"] for r in observed):
        raise ValueError("The capture lacks an actual drive window")
    length = sum(math.dist(x["pose"][:2],y["pose"][:2]) for x,y in zip(observed,observed[1:]))
    if length<.25 or abs(length-motion["traveled_m"])>1e-5 or observed[-1]["permitted"]:
        raise ValueError("The physical arrival or stopped witness is absent")
    goal = [mission["manifest"]["fixed_route_points"][r["waypoint"]-1] for r in motion["waypoints"]]
    if len(ordered_passages(observed,goal))!=len(goal):
        raise ValueError("Ordered waypoints must have been driven before the demonstration")
    raw = sorted(Path(check["raw"]).glob("step_*.npz"))
    return dict(site=site,model=receipt["model"],run=str(run),path=check["data"],steps=check["steps"],
                arrival=motion,inputs=receipt["inputs"]|fingerprints([report,*raw]))


def audit_run(run):
    protocol = run/"capture_protocol.json"
    truth = run/"nav_truth.jsonl"
    mission_file = run/"mission.json"
    registered, mission = read(protocol),read(mission_file)
    require_hashes(registered["inputs"])
    if registered["schema"]!=CAPTURE or mission["physical_can"] is not False:
        raise ValueError("Only the private original-route software experiment is accepted")
    trace = read_trace(truth)
    fixed = mission["manifest"]["fixed_route_points"]
    result = run/"verified_collection.json"
    complete = False
    if result.is_file():
        status = read(result)
        require_hashes(status["inputs"])
        if (len(fixed)!=23 or not status["full_route"] or len(ordered_passages(trace,fixed))!=23 or
                mission["status"]!="complete_route"):
            raise ValueError("A full-route claim must pass the 23-point raw trace audit")
        complete = True
    captured = [audit_pick(run,r,mission,trace) for r in mission.get("captures",())]
    for row in captured:
        row["route_complete"] = complete
        row["retained_to_finish"] = complete and any(c["model"]==row["model"] and c["inside_tray"]
                                                     for c in mission["final_cargo"])
    consumed = [protocol,truth,mission_file]+([result] if complete else [])
    return captured, mission.get("refused",[]), fingerprints(consumed)


def build(coverage, runs, destination):
    source = read(coverage)
    require_hashes(source["inputs"])
    if source["schema"]!=COVERAGE:
        raise ValueError("Require the original-orchard full-route fruit inventory")
    by_site,rejected = defaultdict(list),defaultdict(list)
    all_inputs = source["inputs"]|fingerprints([coverage,Path(__file__)])
    for run in runs:
        samples, refused, inputs = audit_run(run)
        all_inputs |= inputs
        for row in samples:
            by_site[row["site"]].append(row)
            all_inputs |= row["inputs"]
        for row in refused:
            rejected[row["site"]].append(row|dict(run=str(run)))
    items = {}
    for entry in source["rows"]:
        site = entry["site"]
        sample = by_site.get(site,[])
        attempts = rejected.get(site,[])
        full = [s for s in sample if s["route_complete"]]
        state = ("full_route_sample" if full else "partial_route_sample" if sample else
                 "attempt_failed_not_ruled_out" if attempts else entry["state"])
        items[site] = dict(tree=entry["tree"],state=state,full_route=full,partial=[s for s in sample if not s["route_complete"]],
                           attempts=attempts,retained_to_finish=sum(s["retained_to_finish"] for s in full))
    if (set(by_site)|set(rejected))-items.keys():
        raise ValueError("A recorded target was not an original fruit")
    total = sum(len(row["full_route"]) for row in items.values())
    summary = dict(complete_route_samples=total,partial_samples=sum(len(r["partial"]) for r in items.values()),
                   fruit_states=dict(Counter(r["state"] for r in items.values())))
    save(destination,dict(schema=SCHEMA,inputs=all_inputs,summary=summary,sites=items))
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    path = lambda p:Path(p).resolve()
    parser.add_argument("--coverage",type=path,required=True)
    parser.add_argument("--output",type=path,required=True)
    parser.add_argument("--run",type=path,action="append",default=[])
    a = parser.parse_args()
    build(a.coverage,a.run,a.output)
