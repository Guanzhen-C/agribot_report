"""Replay registered station trials after an exclusive-write error before physics."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import orchard_station_qualification as trial
from .approach_capture import fingerprints, require_hashes
from .catalog import file_hash
from .joint_stations import read, save


REVISION = "atomic-private-spawn-manifest-v85"


def freeze(old, root):
    old_geom, old_arm, order = (old/name for name in ("geometry.json", "arm_predicted.json", "drive_order.json"))
    geom, arm, schedule = map(read, (old_geom, old_arm, order))
    if (geom["schema"] != trial.SCHEMA or geom.get("reissue") or file_hash(old_geom) != schedule["geometry_sha256"] or
            file_hash(old_arm) != schedule["predictions_sha256"]):
        raise ValueError("Use the original unchanged schedule")
    signed = geom["inputs"] | arm["inputs"] | fingerprints([Path(__file__), old_geom, old_arm, order])
    for station in schedule["stations"]:
        for repeat in schedule["repeats"]:
            run = old/"probes"/station/repeat
            receipt, log = run.with_suffix(".json"), run.with_suffix(".log")
            result = read(receipt)
            sig = result["inputs"]
            require_hashes(sig)
            if (result["returncode"] == 0 or (run/"map_preflight.json").exists() or (run/"gazebo.log").exists() or
                    "FileExistsError" not in log.read_text() or "scene/rdk/mission.json" not in log.read_text()):
                raise ValueError("Reissue requires the same prephysics failure in every case")
            signed |= sig | fingerprints([receipt])
    require_hashes(signed)
    root.mkdir(parents=True, exist_ok=False)
    save(root/"geometry.json", geom | dict(inputs=signed,reissue=REVISION,unlaunched=str(order)))
    save(root/"arm_predicted.json", arm | dict(inputs=signed | fingerprints([root/"geometry.json"])))


def replacement(case, repeat):
    scene = case/repeat/"scene"
    manifest = scene/"rdk/mission.json"

    def update(path, data):
        if path != manifest:
            return save(path, data)
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected a generated private mission manifest")
        tmp = path.with_suffix(".spawn.json")
        save(tmp, data)
        tmp.replace(path)

    return update


def worker(case, repeat):
    with patch.object(trial, "save", replacement(case, repeat)):
        trial.worker(case, repeat)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("freeze","record","worker"))
    for key in ("root","old"):
        parser.add_argument("--"+key, type=lambda v:Path(v).resolve(), required=key=="root")
    parser.add_argument("--repeat",choices=trial.REPEATS)
    args = parser.parse_args()
    if args.command=="freeze":
        freeze(args.old, args.root)
    elif args.command=="record":
        if read(args.root/"geometry.json").get("reissue") != REVISION:
            raise ValueError("Invalid private reissue")
        with patch.object(trial, "__spec__", __spec__):
            trial.record(args.root)
    else:
        worker(args.root, args.repeat)
