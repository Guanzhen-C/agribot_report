"""Reissue only common pre-Gazebo initial height vetoes without replacing any outcome."""

import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

from . import orchard_contact_confirmation as study
from . import orchard_mobile_ground_spawn as ground
from .approach_capture import fingerprints, require_hashes
from .joint_stations import read, save
from .orchard_terrain_spawn_diagnostic import CLEARANCE_M, LARGEST_CORRECTION_M, corrected_height, wheel_clearance


REVISION = "heldout-prephysics-spawn-clearance-reissue-v92"
ERROR = "RuntimeError: The original spawn would load a wheel into terrain"
MAX_LIFT_M = .045


def geometry(world):
    tree = ET.parse(world)
    car = tree.find("world/model[@name='hil_ackermann']")
    node = car.find("pose")
    start = list(map(float, node.text.split()))
    asset, wheels = wheel_clearance(world, car, start)
    target = corrected_height(wheels)
    lift = target - start[2]
    if (min(r["drop_m"] for r in wheels) >= .004 or not 0. < lift <= MAX_LIFT_M or
            max(r["drop_m"]+lift for r in wheels) >= LARGEST_CORRECTION_M):
        raise ValueError("The uniform minimum-clearance lift leaves the permitted spawn envelope")
    return tree, node, asset, start, wheels, target


def blocked_before_spawn(case, row):
    exit_file, log = case / "exit.json", case / "run.log"
    if not exit_file.is_file():
        return None
    exit_ = read(exit_file)
    out = case / "trial"
    if (exit_["job"] != row or not exit_["code"] or log.read_text().splitlines()[-1] != ERROR or
            any((out / n).exists() for n in ("gazebo.log", "mission.json", "nav_truth.jsonl", "harvest.json"))):
        return None
    source = out / "scene/world.sdf"
    _, _, asset, before, wheels, target = geometry(source)
    return (dict(height=target, before=before, wheel_drop_m=[q["drop_m"] for q in wheels]),
            exit_["inputs"] | fingerprints([exit_file, log, source, asset]))


def freeze(original, root):
    lock = original / "roster.json"
    roster = read(lock)
    if roster["schema"] != study.SCHEMA or roster.get("spawn_reissue"):
        raise ValueError("Use the original untouched confirmation run")
    signed = roster["inputs"] | fingerprints([lock, Path(__file__), Path(ground.__file__)])
    groups = {}
    for row in roster["cases"]:
        groups.setdefault(row["park_id"], []).append(row)
    candidates = {}
    for tag, rows in groups.items():
        common = [blocked_before_spawn(original / r["id"], r) for r in rows]
        if any(r is None for r in common):
            continue
        geometry0 = common[0][0]
        if len(rows) != len(study.live.POLICIES) or any(v[0] != geometry0 for v in common):
            raise ValueError("A single common lift must apply to every original method")
        for row, (spec, evidence) in zip(rows, common, strict=True):
            candidates[row["id"]] = spec, evidence
    if not candidates:
        raise ValueError("No complete policy block was vetoed before physics for the same initial height")
    require_hashes(signed)
    root.mkdir(parents=True, exist_ok=False)
    cases = []
    for row in roster["cases"]:
        if row["id"] not in candidates:
            continue
        spec, evidence = candidates[row["id"]]
        cfg = original / row["id"] / "protocol.json"
        p = read(cfg)
        require_hashes(evidence)
        selected = dict(spawn_reissue=REVISION, original=str(cfg), clearance=spec)
        dest = root / row["id"] / "protocol.json"
        dest.parent.mkdir()
        save(dest, p | selected | dict(inputs=p["inputs"] | evidence | fingerprints([cfg, Path(__file__)])))
        signed |= evidence | fingerprints([cfg, dest])
        cases.append(row)
    save(root / "roster.json", roster | dict(inputs=signed, cases=cases, spawn_reissue=REVISION, original=str(lock),
         scope="Separate infrastructure reissue, same already-assigned outcomes kept in the original ledger. "
               "Only Z before Gazebo initialization varies. Not an independent attempt per park."))
    print(json.dumps(dict(attempts=len(cases), park_ids=sorted({r["park_id"] for r in cases}))), flush=True)


def worker(root):
    p = read(root / "protocol.json")
    if p.get("spawn_reissue") != REVISION:
        raise ValueError("No authorized one-time private altitude correction")
    require_hashes(p["inputs"])
    with (patch.object(ground, "geometry", geometry),
          patch.object(study.tolerance.mobile, "modelled_spawn", lambda scene, args:
                       ground.spawn(scene, args, p["clearance"]))):
        study.worker(root)


def audit(root, output):
    roster = read(root / "roster.json")
    if roster.get("spawn_reissue") != REVISION:
        raise ValueError("Expected the isolated clearance reissue")
    for row in roster["cases"]:
        trial = root / row["id"] / "trial"
        cfg = read(trial.parent / "protocol.json")["clearance"]
        proof = read(trial / "scene/terrain_spawn.json")
        before, after = proof["before"], proof["after"]
        if (proof["schema"] != ground.REVISION or before != cfg["before"] or before[:2] != after[:2] or
                before[3:] != after[3:] or after[2] != cfg["height"] or proof["wheels"] is None or
                not math.isclose(min(proof["final_drop_m"]), CLEARANCE_M, abs_tol=1e-9)):
            raise ValueError("The measured initial height was not the only spawn change")
    study.audit(root, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("freeze", "record", "worker", "audit"))
    for key in ("root", "original", "output"):
        p.add_argument("--" + key, type=lambda s: Path(s).resolve(), required=key == "root")
    args = p.parse_args()
    if args.command == "freeze":
        freeze(args.original, args.root)
    elif args.command == "record":
        with patch.object(study.tolerance.cross, "__spec__", __spec__):
            study.tolerance.cross.record(args.root, 100)
    elif args.command == "worker":
        worker(args.root)
    else:
        audit(args.root, args.output)
