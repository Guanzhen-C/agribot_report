"""Screen unsampled original fruit, then register physical teacher trials for qualified poses."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import orchard_fixed_station_retry as fixed
from . import orchard_new_station_collection as frontier
from . import orchard_observed_station_atlas as atlas
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


def screen(a):
    prior = {}
    for root in a.previous:
        path = root / "protocol.json"
        spec = read(path)
        require_hashes(spec["inputs"])
        if "tasks" not in spec:
            if not spec.get("candidates") or spec.get("total_original_fruit", 0) <= 0:
                raise ValueError(f"Not a registered original orchard screen: {path}")
            spec = spec | {"tasks": spec["candidates"]}
        prior[path] = spec

    def prior_reader(path):
        return prior[path] if path in prior else read(path)

    def protocol_writer(path, spec):
        if path == a.output / "protocol.json":
            spec = spec | {"inputs": spec["inputs"] | fingerprints([Path(__file__)])}
        save(path, spec)

    with patch.object(atlas, "read", prior_reader), patch.object(atlas, "save", protocol_writer):
        atlas.prepare(a.route, a.ledger, a.progress, a.catalogue, a.previous, a.output, a.count)
    atlas.native(a.output, a.angles)


def register(a):
    path = a.screen / "arm_preflight.json"
    proof = read(path)
    require_hashes(proof["inputs"])
    source = a.screen / "protocol.json"
    if proof["schema"] != frontier.NATIVE_ARM or any(
        proof["inputs"].get(name) != digest for name, digest in fingerprints([source]).items()
    ):
        raise ValueError("Require the native planning record from this screen")
    qualified = [row for row in proof["results"] if any(
        frontier.native_station(proof, row["site"], park) for park in row["passing"]
    )]
    if not qualified:
        print(json.dumps({"registered": 0, "scope": "No new fruit passed this native screen"}), flush=True)
        return
    plan = a.output.with_name(a.output.name + "_unfixed")
    frontier.prepare(SimpleNamespace(
        fixed=a.route / "fixed_route.json", ledger=a.ledger, coverage=a.route / "aisle_fruit_coverage.json",
        bench=a.bench, wood=a.wood, reports=a.screen, root=plan, exclude=[], held_tree=[],
        count=min(24, len({row["tree"] for row in qualified})),
    ))
    fixed.prepare(plan, a.fixture, a.output)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command, fields in (
        ("screen", ("route", "ledger", "progress", "catalogue", "output")),
        ("register", ("route", "ledger", "screen", "bench", "wood", "fixture", "output")),
    ):
        sub = commands.add_parser(command)
        for field in fields:
            sub.add_argument("--" + field, type=lambda s: Path(s).resolve(), required=True)
        if command == "screen":
            sub.add_argument("--previous", action="append", default=[], type=lambda s: Path(s).resolve())
            sub.add_argument("--count", type=int, choices=range(1, 81), default=60)
            sub.add_argument("--angles", type=int, choices=range(1, 25), default=11)
    args = parser.parse_args()
    (screen if args.command == "screen" else register)(args)
