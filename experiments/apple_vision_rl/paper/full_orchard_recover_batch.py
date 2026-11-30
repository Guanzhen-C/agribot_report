"""Reuse untried stations from an admitted full-route plan after a capture abort."""

import argparse
from collections import defaultdict
import math
from pathlib import Path

from . import full_orchard_aligned_plan as aligned
from .approach_capture import fingerprints, require_hashes
from .full_orchard_collect import load_plan
from .full_orchard_rolling_campaign import FAILURES, audit_terminal, same_park
from .full_orchard_route import ordered_legs
from .joint_stations import read, save


def remaining_stops(legs, visits):
    by_site = defaultdict(list)
    for visit in visits:
        by_site[visit["site"]].append(visit)
    stops, lengths, decisions = [], {}, []
    for leg in legs:
        stop = leg["harvest"]
        if not stop:
            continue
        if "lead_in" not in stop or "rejoin" in stop:
            raise ValueError("Recovery requires a previously aligned batch without a separate lane rejoin")
        lead = math.dist(stop["lead_in"][:2], stop["pose"][:2])
        keep = []
        for site in stop["sites"]:
            past = by_site[site]
            completed = [r for r in past if r["status"] == "captured_full_route"]
            failed = [r for r in past if r["status"] in FAILURES and same_park(r["park"]["pose"], stop["pose"])]
            reason = "already_collected" if completed else "same_park_failed" if failed else "pending"
            decisions.append(dict(site=site, pose=stop["pose"], decision=reason,
                                  witnesses=completed or failed))
            if reason == "pending":
                keep.append(site)
                lengths[site] = lead
        if keep:
            stops.append({k: v for k, v in stop.items() if k != "lead_in"} | dict(sites=keep))
    return stops, lengths, decisions


def run(campaign, source, history, output):
    plan, _ = load_plan(source, allow_unloading=True)
    inventory_path = campaign / "route_fruit_inventory.json"
    inventory = read(inventory_path)
    anchors = inventory["anchors"]
    if [r["pose"] for r in anchors] != plan["fixed_waypoints"]:
        raise ValueError("Recovery must keep the exact original twenty-three point route")
    visits, sources = [], plan["inputs"] | inventory["inputs"]
    for directory in dict.fromkeys(history):
        history_visits, signed = audit_terminal(directory)
        require_hashes(signed)
        visits.extend(history_visits)
        sources |= signed
    stops, lengths, decisions = remaining_stops(plan["legs"], visits)
    inputs = sources | fingerprints([source, inventory_path, Path(__file__)])
    require_hashes(inputs)
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / "station_selection.json"
    save(snapshot, dict(inputs=inputs, source=str(source), decisions=decisions, retained=list(lengths),
                        scope="No motion or grasp evidence. Only previously admitted exact pending stops."))
    if not stops:
        return True
    proposal = output / "capture_pass_unaligned.json"
    clean = {k: v for k, v in plan.items() if k != "teacher_hints"}
    save(proposal, clean | dict(legs=ordered_legs(anchors, stops), inputs=inputs | fingerprints([snapshot])))
    return aligned.run(campaign, proposal, output / "aligned", lengths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    path = lambda value: Path(value).resolve()
    for key in ("campaign", "source", "output"):
        parser.add_argument("--" + key, type=path, required=True)
    parser.add_argument("--run", type=path, action="append", required=True)
    args = parser.parse_args()
    if not run(args.campaign, args.source, args.run, args.output):
        raise SystemExit(1)
