"""Relaunch unchanged wheel-frame assignments after a prephysics file error."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import orchard_wheel_friction_axis as study
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_station_reissue import replacement


REVISION = "atomic-private-wheel-frame-spawn-v93"


def freeze(original, root):
    source = original / "roster.json"
    roster = read(source)
    if roster["schema"] != study.SCHEMA or roster.get("reissue") or len(roster["cases"]) != 8:
        raise ValueError("Expected the original complete development roster")
    signed = roster["inputs"] | fingerprints([source, Path(__file__)])
    plans = []
    for row in roster["cases"]:
        folder = original / row["id"]
        protocol, receipt, log = (folder / n for n in ("protocol.json", "exit.json", "run.log"))
        report = read(receipt)
        text = log.read_text().splitlines()[-1]
        if (report["job"] != row or not report["code"] or
                not text.startswith("FileExistsError:") or "scene/rdk/mission.json" not in text or
                any((folder / "trial" / p).exists() for p in ("gazebo.log", "nav_truth.jsonl", "harvest.json"))):
            raise ValueError("Do not replace a result that may have started physics")
        signed |= report["inputs"] | fingerprints([protocol, receipt, log])
        plans.append((row, read(protocol), receipt))
    require_hashes(signed)
    root.mkdir(parents=True, exist_ok=False)
    for row, config, receipt in plans:
        path = root / row["id"] / "protocol.json"
        path.parent.mkdir()
        save(path, config | dict(reissue=REVISION, blocked_run=str(receipt),
                                inputs=config["inputs"] | fingerprints([receipt, Path(__file__)])))
        signed |= fingerprints([path])
    save(root / "roster.json", roster | dict(inputs=signed, reissue=REVISION, original=str(source),
         scope="Same eight assignments; only the atomic write to the private spawn manifest is corrected."))


def worker(case):
    p = read(case / "protocol.json")
    if p.get("reissue") != REVISION:
        raise ValueError("Unexpected write-path reissue")
    with patch.object(study.station, "save", replacement(case, "trial")):
        study.worker(case)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    p.add_argument("--original", type=lambda s: Path(s).resolve())
    p.add_argument("--root", required=True, type=lambda s: Path(s).resolve())
    a = p.parse_args()
    if a.command == "freeze":
        freeze(a.original, a.root)
    elif a.command == "record":
        with patch.object(study.runner, "__spec__", __spec__):
            study.runner.record(a.root, 8)
    elif a.command == "worker":
        worker(a.root)
    else:
        study.audit(a.root)
