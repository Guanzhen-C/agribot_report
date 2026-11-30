"""Retake terminal failed evaluation-only panoramas with the original teacher checks."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from . import collect_held_panorama_demonstrations as held, collect_side_overview_demonstrations as capture
from . import orchard_stowed_collection as batch
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read,save


def freeze(prior,root):
    original = prior/"protocol.json"
    terminal = prior/"summary.json"
    config = read(original)
    if config["purpose"]!=held.PURPOSE:
        raise ValueError("Retry only a sealed evaluation-only capture")
    old = read(terminal)
    if old["failures"]+old["successes"]!=len(config["tasks"]):
        raise ValueError("A teacher take is not terminal")
    candidates = []
    pins = config["inputs"]|fingerprints([original,terminal,Path(__file__)])
    for row in config["tasks"]:
        result = prior/"results"/(row["key"]+".json")
        log = result.with_suffix(".log")
        attempted = read(result)
        if attempted["case"]!=row:
            raise ValueError("The previous outcome belongs to a different orchard stop")
        if (not attempted["verified"] and attempted["exit"] and
                "No physically checkable grasp angle reaches the original tray" in log.read_text()):
            candidates.append(row)
            pins |= fingerprints([result,log])
    if not candidates:
        raise ValueError("No failed advance-rehearsal attempts qualify")
    require_hashes(pins)
    root.mkdir(parents=True,exist_ok=False)
    save(root/"protocol.json",config|dict(tasks=candidates,inputs=pins,
        capture_preset="original collision-checked candidate, grasp, and post-grasp carry teacher",
        registered_primary=str(prior)))
    print(json.dumps(dict(retries=[r["site"] for r in candidates])),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("freeze","run","worker"))
    for k in ("root","prior"):
        p.add_argument("--"+k,type=lambda s:Path(s).resolve(),required=k=="root")
    p.add_argument("--key")
    a = p.parse_args()
    if a.command=="freeze":
        freeze(a.prior,a.root)
    elif read(a.root/"protocol.json")["purpose"]!=held.PURPOSE:
        raise ValueError("The retry is not reserved for evaluation")
    elif a.command=="worker":
        with patch.object(capture.teacher,"worker",capture.teacher.feedback.worker):
            capture.worker(a.root,a.key)
    else:
        with patch.object(batch,"__spec__",__spec__):
            batch.campaign(a.root)
