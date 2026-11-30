"""Queue original fruit without dense custody data, preserving the whole-orchard census."""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

from . import orchard_stowed_collection as batch, orchard_rehearsed_loaded_batch as checked
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


def prepare(a):
    ledger, inventory = read(a.ledger), read(a.inventory)
    proof_inventory = {row["site"]: row["tree"] for row in inventory["rows"]}
    recorded = set()
    for path in a.scan.rglob("verified_stow_to_tray.json"):
        proof = read(path)
        if proof.get("schema") == batch.SCHEMA and proof.get("site") in proof_inventory:
            require_hashes(proof["signed"])
            recorded.add(proof["site"])
    eligible = {site:row for site,row in ledger["sites"].items() if site not in recorded and row.get("full_route")}
    previously = set()
    for root in a.attempted:
        for path in (root/"results").glob("*.json"):
            previously.add(read(path)["case"]["site"])
    original_read, original_diverse = batch.read, batch.diverse

    def filtered(path):
        return ledger | {"sites":eligible} if path == a.ledger else original_read(path)

    def order(pool, maximum):
        order = []
        remaining = list(pool)
        while remaining:
            new = [p for p in remaining if p["site"] not in previously]
            selection = original_diverse(new or remaining, len(remaining))
            order += selection
            remaining = [p for p in remaining if p not in selection]
        return order

    registered = a.output.with_name(a.output.name+"_registered_stops")
    with patch.object(batch,"read",filtered), patch.object(batch,"diverse",order):
        batch.freeze(a.ledger, a.inventory, a.bench, a.seed, a.held_tree, 8, registered)
    spec = read(registered/"protocol.json")
    tasks = [row for row in spec["tasks"] if not any(row["offset"])]
    if not tasks:
        raise ValueError("No new original confirmed parking poses are available")
    pins = spec["inputs"] | fingerprints([registered/"protocol.json", a.fixture, Path(__file__)])
    require_hashes(pins)
    a.output.mkdir(parents=True, exist_ok=False)
    save(a.output/"protocol.json", spec | dict(fixture=str(a.fixture), tasks=tasks, inputs=pins,
         scope="Expert data collection only. No fixture or object coordinates are passed to VLA training or inference."))
    queued = {t["site"] for t in tasks}
    census = {}
    for site, tree in proof_inventory.items():
        existing = ledger["sites"].get(site, {})
        if site in recorded:
            state = "has_dense_physical_custody"
        elif site in queued:
            state = "queued_observed_clear_park"
        elif tree in spec["excluded"]:
            state = "independent_tree_reserve"
        elif site in eligible:
            state = "has_route_pick_no_cleared_park_this_round"
        else:
            state = "requires_native_feasibility_and_collection"
        census[site] = dict(tree=tree, state=state, previous_attempt=site in previously,
                            prior_full_routes=len(existing.get("full_route", [])))
    counts = dict(Counter(row["state"] for row in census.values()))
    save(a.output/"census.json", dict(sites=census, counts=counts, total=len(census)))
    print(json.dumps(dict(counts=counts, queued=len(tasks), trees=len({r["tree"] for r in tasks}))), flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "run", "worker"))
    p.add_argument("--root", type=lambda s:Path(s).resolve(), required=True, dest="output")
    for key in ("inventory", "ledger", "bench", "seed", "fixture", "scan"):
        p.add_argument("--"+key,type=lambda s:Path(s).resolve())
    p.add_argument("--attempted", action="append", default=[], type=lambda s:Path(s).resolve())
    p.add_argument("--held-tree", action="append", default=[], type=int)
    p.add_argument("--key")
    a = p.parse_args()
    if a.command == "prepare":
        if not all(getattr(a,k) for k in ("inventory", "ledger", "bench", "seed", "fixture", "scan")):
            p.error("Preparation requires the original inventory and verified references")
        prepare(a)
    elif a.command == "worker":
        checked.worker(a.output, a.key)
    else:
        with patch.object(batch,"__spec__",__spec__):
            batch.campaign(a.output)
