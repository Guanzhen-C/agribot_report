"""Reissue the mobile branch with the generated manifest, not its map metadata."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import orchard_physical_outcome_cross as study
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save


REVISION = "generated-mission-safety-field-reissue-v89"
SIGNAL = "KeyError: 'can_required_for_motion'"
FIELDS = ("can_required_for_motion", "hpm6750_enabled")


def checked_map(original):
    def prepare(catalogue, args, scene):
        info, topics = original(catalogue, args, scene)
        path = scene / "rdk/mission.json"
        if path.is_symlink():
            raise RuntimeError("Use only a new private simulator mission")
        manifest = read(path)
        permitted = {k: manifest[k] for k in FIELDS}
        if any(permitted[k] is not False for k in FIELDS):
            raise RuntimeError("Take measurements only in the software simulator")
        return info | permitted, topics
    return prepare


def freeze(old, root):
    previous = old / "roster.json"
    prior = read(previous)
    cases = [r for r in prior["cases"] if r["mode"] == "mobile"]
    signed = prior["inputs"] | fingerprints([previous, Path(__file__)])
    configs = {}
    if not cases:
        raise ValueError("No registered mobile experiments to reissue")
    for row in cases:
        where = old / row["id"]
        p, r = where / "protocol.json", where / "exit.json"
        log, out = where / "run.log", where / "trial"
        record = read(r)
        if (record["job"] != row or record["code"] == 0 or SIGNAL not in log.read_text() or
                any((out / f).exists() for f in ("gazebo.log", "nav_truth.jsonl", "mission.json", "harvest.json"))):
            raise ValueError("Reissue only the originally registered trials that stopped before any physics")
        signed |= record["inputs"] | fingerprints([p, r, log])
        configs[row["id"]] = read(p)
    require_hashes(signed)
    root.mkdir(parents=True, exist_ok=False)
    protocols = []
    for row in cases:
        case = root / row["id"]
        case.mkdir()
        original = (old / row["id"] / "protocol.json").resolve()
        program = case / "protocol.json"
        save(program, configs[row["id"]] | dict(reissue=REVISION, original=str(original), inputs=signed))
        protocols.append(program)
    save(root / "roster.json", prior | dict(inputs=signed | fingerprints(protocols), cases=cases,
         reissue=REVISION, original=str(previous), scope="Same four assigned physical procedures. Read the real private "
         "mission flags before the first Gazebo tick. No route, target, action, fixture, model or safety threshold change."))
    print(json.dumps(dict(reissued=[r["id"] for r in cases])), flush=True)


def worker(case):
    from . import mobile_trial

    p = read(case / "protocol.json")
    if p.get("reissue") != REVISION or p["study_mode"] != "mobile":
        raise ValueError("Only the prior pre-physics launch errors may be reissued")
    original = read(Path(p["original"]))
    if {k: v for k, v in p.items() if k not in ("reissue", "original", "inputs")} != {
            k: v for k, v in original.items() if k != "inputs"}:
        raise ValueError("Do not change the registered vehicle or observation intervention")
    with patch.object(mobile_trial, "prepare_mobile", checked_map(mobile_trial.prepare_mobile)):
        study.worker(case, case / "trial")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker"))
    for name in ("root", "old"):
        p.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=name == "root")
    args = p.parse_args()
    if args.command == "freeze":
        freeze(args.old, args.root)
    elif args.command == "record":
        with patch.object(study, "__spec__", __spec__):
            study.record(args.root, 100)
    else:
        worker(args.root)
