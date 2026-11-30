"""Verify actual travel and custody for newly added full-route demonstrations."""

import argparse
import math
from pathlib import Path

from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import UNLOAD_MODE, WAYPOINT_RADIUS_M, ordered_passages, read_trace
from .full_orchard_dataset import SCHEMA as LEDGER
from .full_orchard_rolling_campaign import audit_terminal
from .joint_stations import read, save


def unique_rows(rows, name):
    by_model = {row["model"]:row for row in rows}
    if len(by_model) != len(rows):
        raise ValueError(f"Duplicate {name} evidence for the same fruit")
    return by_model


def custody(terminal, mission):
    captures = unique_rows(terminal["captures"], "capture")
    unloads = unique_rows(terminal["unloads"], "unload")
    remaining = unique_rows(mission["final_cargo"], "final cargo")
    actual = {r["model"]:r["site"] for r in captures.values()}
    if (terminal["unloads"] != mission.get("unloads", []) or set(unloads)&set(remaining) or
            set(actual) != set(unloads)|set(remaining) or any(not r["inside_tray"] for r in remaining.values())):
        raise ValueError("Verify custody of each picked fruit, unloaded or still in the tray")
    pickup = unique_rows([r for r in mission["events"] if r["event"] == "collection_pick_verified"], "pickup event")
    unloaded = unique_rows([r for r in mission["events"] if r["event"] == "collection_simulation_unloaded"], "unload event")
    if set(pickup) != set(actual) or set(unloaded) != set(unloads):
        raise ValueError("Physical records disagree with the chronological events")
    for model, row in unloads.items():
        event = unloaded[model]
        if (not row["inside_tray"] or row["mode"] != UNLOAD_MODE or actual[model] != row["site"] or
                any(event[k] != v for k, v in row.items()) or pickup[model]["sim_time"] >= event["sim_time"]):
            raise ValueError("The fruit has no verified pre-unload deposit")
    if any(pickup[m]["site"] != actual[m] for m in pickup):
        raise ValueError("Pickup identified a different fruit")
    return dict(picks=list(actual.values()), audited_unloads=[actual[m] for m in unloads],
                retained_at_end=[actual[m] for m in remaining])


def dataset_paths(ledger):
    if ledger["schema"] != LEDGER:
        raise ValueError("Require the verified complete-route ledger")
    samples = [(r["path"], (site, r["steps"])) for site, row in ledger["sites"].items() for r in row["full_route"]
               if r["site"] == site and r["route_complete"] is True]
    paths = dict(samples)
    if len(paths) != len(samples) or len(paths) != ledger["summary"]["complete_route_samples"]:
        raise ValueError("Each complete training file must be unique and have a completed route")
    return paths


def verify(previous, ledger, fixed, runs, out):
    prior, current, route = map(read, (previous, ledger, fixed))
    prior_ledger = Path(prior["ledger"])
    old = read(prior_ledger)
    inputs = prior["inputs"] | current["inputs"] | old["inputs"] | route["inputs"] | fingerprints(
        [previous, prior_ledger, ledger, fixed, Path(__file__)])
    require_hashes(inputs)
    before, after = dataset_paths(old), dataset_paths(current)
    history = list(map(Path, prior["runs"]))
    if set(history)&set(runs) or len(set(runs)) != len(runs) or old["sites"].keys() != current["sites"].keys():
        raise ValueError("Use distinct new runs and the unchanged original orchard roster")
    if any(after.get(p) != v for p, v in before.items()) or len(route["waypoints"]) != 23:
        raise ValueError("Keep the original route and every previous complete recording")
    added_paths, reports = {}, []
    latest = Path(prior["latest_completed"])
    for run in runs:
        mission, raw, protocol = run/"mission.json", run/"nav_truth.jsonl", run/"capture_protocol.json"
        data, archive = read(mission), read(protocol)
        plan = read(Path(archive["plan"]))
        if plan["fixed_waypoints"] != route["waypoints"] or plan["source"] != route["source"] or plan["full_map"] != route["map"]:
            raise ValueError("The original orchard route or map changed")
        visits, proof = audit_terminal(run)
        inputs |= proof | fingerprints([mission, raw, protocol])
        trace = read_trace(raw)
        points = ordered_passages(trace, route["waypoints"])
        result = dict(run=str(run), state=data["status"], waypoint_passes=points, visits=visits,
                      odometry_length_m=sum(math.dist(a["pose"][:2], b["pose"][:2]) for a,b in zip(trace, trace[1:])))
        if data["status"] == "complete_route":
            terminal = run/"verified_collection.json"
            check = read(terminal)
            endpoint = math.dist(trace[-1]["pose"][:2], route["waypoints"][-1][:2])
            if check["full_route"] is not True or len(points) != 23 or endpoint > WAYPOINT_RADIUS_M:
                raise ValueError("Did not independently witness all original waypoints and the endpoint")
            captured = custody(check, data)
            result |= captured | dict(endpoint_error_m=endpoint, refused=[r["site"] for r in check["refused"]])
            for event in check["captures"]:
                receipt = run/"episodes"/event["site"]/"accepted.json"
                witnessed = read(receipt)
                if witnessed["data"] != event["data"] or event["data"] in before or event["data"] in added_paths:
                    raise ValueError("Missing or duplicated complete recording")
                added_paths[event["data"]] = (event["site"], witnessed["steps"])
                inputs |= event["inputs"] | witnessed["inputs"] | fingerprints([receipt])
            inputs |= check["inputs"] | fingerprints([terminal])
            latest = run
        reports.append(result)
    if {k:v for k,v in after.items() if k not in before} != added_paths:
        raise ValueError("New training data does not match the independently verified physical pickups")
    identities = {r[0] for r in after.values()}
    new_sites = identities-{r[0] for r in before.values()}
    summary = dict(complete_route_demos=len(after), original_fruit=len(identities), new_sites=sorted(new_sites),
                   partial=current["summary"]["partial_samples"], labeled_actions=sum(r[1] for r in after.values()))
    require_hashes(inputs)
    save(out, dict(inputs=inputs, runs=list(map(str, [*history, *runs])), ledger=str(ledger),
                   latest_completed=str(latest), summary=summary, passes=reports))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    path = lambda value: Path(value).resolve()
    for field in ("previous", "ledger", "fixed", "output"):
        p.add_argument("--"+field, type=path, required=True)
    p.add_argument("--run", type=path, action="append", required=True)
    a = p.parse_args()
    print(verify(a.previous, a.ledger, a.fixed, a.run, a.output), flush=True)
