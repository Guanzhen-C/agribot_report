"""Qualify a stock multi-stop route without sending teacher data to the VLA."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from .approach_capture import fingerprints, require_hashes
from .full_orchard_batch_receipt import custody
from .full_orchard_collect import WAYPOINT_RADIUS_M, load_plan, ordered_passages, read_trace
from .joint_stations import read, save


SCHEMA = "original-multitree-vla-route-admission-v1"
NAV_FIELDS = frozenset(("pose", "sites", "lead_in", "rejoin"))


def navigation_only(source):
    result = {k: source[k] for k in ("schema", "full_map", "source", "local_only", "start", "fixed_waypoints", "pass_order")}
    result["legs"] = [dict(passes=leg["passes"], goals=leg["goals"],
        harvest={k: v for k, v in leg["harvest"].items() if k in NAV_FIELDS} if leg["harvest"] else None)
        for leg in source["legs"]]
    return result | dict(unload_mode=None, scope="Stock original route, three independent held fruits, "
                         "no teacher hints or automatic unload.")


def seal(a):
    source, sites = load_plan(a.plan, allow_unloading=True)
    bank, inventory, verified = map(read, (a.training, a.inventory, a.receipt))
    run = a.receipt.parent
    archive, mission_path, nav = [run/n for n in ("capture_protocol.json", "mission.json", "nav_truth.jsonl")]
    claimed, mission = read(archive), read(mission_path)
    cart = read(Path(source["source"])/"rdk/mission.json")
    if (Path(claimed["plan"]).resolve() != a.plan or verified["full_route"] is not True or
            not mission["executed"] or mission["physical_can"] is not False or mission["status"] != "complete_route" or
            verified["refused"] or verified["captures"] != mission["captures"] or not 2 <= len(sites) <= cart["maximum_harvest_count"] or
            any(len(leg["harvest"]["sites"]) != 1 for leg in source["legs"] if leg["harvest"])):
        raise ValueError("Require original completed evidence, no skips and revisits, and real tray capacity")
    ordered = [r["site"] for r in verified["captures"]]
    measured = custody(verified, mission)
    if ordered != sites or measured["picks"] != sites:
        raise ValueError("A parking pose is not a witness for a different fruit or route order")
    all_rows = read_trace(nav)
    traversed = ordered_passages([r for r in all_rows if r["permitted"]], source["fixed_waypoints"])
    if ([r["waypoint"] for r in traversed] != list(range(1,24)) or
            math.dist(all_rows[-1]["pose"][:2], source["fixed_waypoints"][-1][:2]) > WAYPOINT_RADIUS_M):
        raise ValueError("All original 23 points and the end position must be witnessed by raw odometry")
    inventory_map = {r["site"]: r["tree"] for r in inventory["rows"]}
    if len(inventory_map) != len(inventory["rows"]) or [r["pose"] for r in inventory["anchors"]] != source["fixed_waypoints"]:
        raise ValueError("Do not mix original fruit inventories or waypoint arrangements")
    folds = {}
    for row in bank["rows"]:
        folds.setdefault(row["tree"], set()).add(row["split"])
    trees = [inventory_map[s] for s in sites]
    if len(set(trees)) != len(sites) or any(not folds.get(t) or "train" in folds[t] or t in a.previously_reviewed for t in trees):
        raise ValueError("Each site must come from a distinct, independently reserved original tree")
    pins = source["inputs"] | inventory["inputs"] | claimed["inputs"] | verified["inputs"] | fingerprints([
        a.plan, a.training, a.inventory, a.receipt, archive, mission_path, nav, Path(__file__)])
    evidence = []
    for proof in verified["captures"]:
        site, model = proof["site"], proof["model"]
        receipt = run/"episodes"/site/"accepted.json"
        record = read(receipt)
        if ((record["site"], record["model"], record["data"]) != (site, model, proof["data"]) or record["steps"] < 1 or
                claimed["model_for"][site] != model):
            raise ValueError("A source demonstration must be from the same original orchard fruit")
        pins |= record["inputs"] | fingerprints([receipt, Path(record["data"])])
        evidence.append(dict(site=site, tree=inventory_map[site], source_receipt=str(receipt),
                             teacher_released_and_verified_in_tray=True))
    require_hashes(pins)
    plan = navigation_only(source) | dict(inputs=pins)
    with TemporaryDirectory() as directory:
        draft = Path(directory)/"capture_pass.json"
        save(draft, plan)
        _, checked = load_plan(draft)
        if checked != sites:
            raise ValueError("Removing teacher data must not change any vehicle waypoint or fruit")
    a.output.mkdir(parents=True, exist_ok=False)
    sealed = a.output/"capture_pass.json"
    save(sealed, plan)
    result = dict(schema=SCHEMA, waypoints=len(traversed), evidence=evidence, stock_tray_capacity=cart["maximum_harvest_count"],
                  source_teacher_previously_unloaded=measured["audited_unloads"], new_route_retains_all=True,
                  plan=str(sealed), inputs=pins | fingerprints([sealed]), vla_motion_not_tested=True)
    save(a.output/"qualified_route.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "inputs"}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("plan", "training", "inventory", "receipt", "output"):
        p.add_argument("--"+field, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--previously-reviewed", nargs="+", type=int, default=[])
    seal(p.parse_args())
