"""Physically test the original native stations not scheduled in earlier batches."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import orchard_fixed_station_retry as fixed
from . import orchard_new_station_collection as frontier
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


def prepare(pool, previous, fixture, out):
    pool = pool / "protocol.json"
    selected = read(pool)
    old = [folder / "protocol.json" for folder in previous]
    seen = set()
    if selected["schema"] != frontier.SCHEMA or fixture.name != fixed.FIXED_PARKING_LIBRARY:
        raise ValueError("Require the native original-scene pool and its software-only parking fixture")
    pins = selected["inputs"] | fingerprints([pool, fixture, Path(__file__), Path(fixed.__file__), *old])
    for path in old:
        prior = read(path)
        if prior["schema"] != selected["schema"] or prior["source"] != selected["source"]:
            raise ValueError("Separate fruit inventory cannot be used to mark original trials")
        seen.update(c["site"] for c in prior["tasks"])
        pins.update(prior["inputs"])
    tasks = [case for case in selected["tasks"] if case["site"] not in seen]
    if not tasks or len({c["site"] for c in tasks}) != len(tasks):
        raise ValueError("Only new, distinct original stations can enter this batch")
    require_hashes(pins)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "protocol.json", selected | dict(inputs=pins, tasks=tasks, fixture=str(fixture),
         scope="Previously unscheduled original native plans; the physical pick and tray evidence must still be verified."))
    print(json.dumps(dict(new_original_stations=len(tasks), sites=[c["site"] for c in tasks])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "run", "worker"))
    as_path = lambda s: Path(s).resolve()
    p.add_argument("--root", type=as_path, required=True)
    p.add_argument("--pool", type=as_path)
    p.add_argument("--previous", type=as_path, action="append", default=[])
    p.add_argument("--fixture", type=as_path)
    p.add_argument("--key")
    a = p.parse_args()
    if a.command == "prepare":
        if not (a.pool and a.previous and a.fixture):
            p.error("Both the complete original native candidate pool and earlier batches are needed")
        prepare(a.pool, a.previous, a.fixture, a.root)
    elif a.command == "worker":
        fixed.worker(a.root, a.key)
    else:
        with patch.object(frontier.batch, "__spec__", __spec__):
            frontier.batch.campaign(a.root)
